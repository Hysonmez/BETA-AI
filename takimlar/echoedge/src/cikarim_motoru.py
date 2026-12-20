"""Ortak ONNX Runtime / TIDL (C7x) çıkarım motoru.

Ses modeli (GemstoneAudioMobileNetV2 v2, 8 sınıf, 3 sn) ve IMU modeli
(SeismicNetTiny, 2 sınıf, 2 sn) için `TIDLExecutionProvider` varsa donanım
hızlandırıcısında, yoksa `CPUExecutionProvider` üzerinde oturum açar.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # Geliştirme ortamında onnxruntime olmayabilir
    ort = None  # type: ignore[assignment]

from src.imu_onuc import DEFAULT_FS, extract_features, load_frontend_config
from src.ses_onuc import (
    EdgeAudio3Ch,
    INSAN_ALT_SINIFLARI,
    SES_V2_SINIFLARI,
    hesapla_v2_insan_skoru,
    sliding_windows,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    e = np.exp(x - np.max(x))
    return (e / np.sum(e)).astype(np.float32)


def _tidl_artefaktlari_tam(art_path: Path) -> bool:
    """`onnxrtMetaData.txt` içinde adı geçen her alt grafiğin net ve io dosyalarının varlığını doğrular.

    Meta dosyası yoksa yalnızca `subgraph_0` aranır. Eksik tek bir dosya TIDL oturumunu
    çalışma anında düşürebileceği için bu durumda CPU'ya geçilir.
    """
    adlar = []
    meta = art_path / "onnxrtMetaData.txt"
    if meta.is_file():
        for satir in meta.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "subGraphName=" in satir:
                adlar.append(satir.split("subGraphName=", 1)[1].strip())
    if not adlar:
        adlar = ["subgraph_0"]
    for ad in adlar:
        if not (art_path / f"{ad}_tidl_net.bin").is_file() or not (art_path / f"{ad}_tidl_io_1.bin").is_file():
            print(f"[UYARI] TIDL artefaktı eksik ({ad}) -> {art_path}; CPU kullanılacak.")
            return False
    return True


def _oturum_ac(
    model_path: str | Path,
    artifacts_dir: Optional[str | Path] = None,
) -> Tuple[Any, str]:
    if ort is None:
        raise RuntimeError(
            "onnxruntime kurulu değil. Gerçek ONNX/TIDL çıkarımı için onnxruntime ortamında çalıştırın."
        )
    m_path = Path(model_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"ONNX model dosyası bulunamadı: {m_path}")

    available = ort.get_available_providers()
    art_path = Path(artifacts_dir) if artifacts_dir else None
    has_tidl_net = bool(art_path and art_path.is_dir() and _tidl_artefaktlari_tam(art_path))

    if has_tidl_net and "TIDLExecutionProvider" in available:
        if hasattr(os, "geteuid") and os.geteuid() != 0:
            print(f"[UYARI] {m_path.name}: TIDLExecutionProvider root yetkisi gerektirir (sudo); CPU kullanılıyor.")
        else:
            try:
                sess = ort.InferenceSession(
                    str(m_path),
                    providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                    provider_options=[
                        {"tidl_tools_path": "", "artifacts_folder": str(art_path)},
                        {},
                    ],
                )
                aktif = sess.get_providers()[0] if sess.get_providers() else "TIDLExecutionProvider"
                return sess, aktif
            except Exception as exc:
                print(f"[UYARI] {m_path.name} için TIDLExecutionProvider başlatılamadı, CPU'ya düşülüyor: {exc}")

    sess = ort.InferenceSession(str(m_path), providers=["CPUExecutionProvider"])
    return sess, "CPUExecutionProvider"


class SesModeli:
    """16 kHz ses -> (1, 3, 64, 301) MobileNetV2-v2 (8 sınıf) çıkarım sarmalayıcısı."""

    def __init__(
        self,
        model_path: str | Path = "model/ses/gemstone_audio_v2.onnx",
        config_path: str | Path = "model/ses/config_v2.json",
        artifacts_dir: Optional[str | Path] = "model/ses/artifacts",
        warmup: bool = True,
    ) -> None:
        self.extractor = EdgeAudio3Ch(config_path)
        self.cfg = self.extractor.cfg
        self.classes: Tuple[str, ...] = tuple(self.cfg.get("classes", SES_V2_SINIFLARI))
        human_set = set(self.cfg.get("fusion_mapping", {}).get("insan_sesi", INSAN_ALT_SINIFLARI))
        self.human_indices = [i for i, c in enumerate(self.classes) if c in human_set]
        self.clip_samples: int = int(self.cfg["audio"]["clip_samples"])
        self.hop_samples: int = int(self.cfg.get("inference", {}).get("window_hop_samples", 16000))

        self.sess, self.provider = _oturum_ac(model_path, artifacts_dir)
        self.input_name = self.sess.get_inputs()[0].name
        if warmup:
            shape = tuple(int(v) for v in self.cfg["model_input"]["shape"])
            self.sess.run(None, {self.input_name: np.zeros(shape, dtype=np.float32)})

    def tahmin_et(self, ses_16k: np.ndarray) -> Dict[str, Any]:
        wins = sliding_windows(ses_16k, clip_samples=self.clip_samples, hop_samples=self.hop_samples)
        probs_list = []
        onuc_ms = 0.0
        model_ms = 0.0
        for w in wins:
            t0 = time.perf_counter()
            x = self.extractor(w)
            t1 = time.perf_counter()
            logits = self.sess.run(None, {self.input_name: x})[0][0]
            t2 = time.perf_counter()
            probs_list.append(_softmax(logits))
            onuc_ms += (t1 - t0) * 1000.0
            model_ms += (t2 - t1) * 1000.0

        probs = np.mean(probs_list, axis=0).astype(np.float32)
        idx = int(np.argmax(probs))
        skor = hesapla_v2_insan_skoru(probs)
        sinif_olasiliklari = {c: float(probs[i]) for i, c in enumerate(self.classes)}
        return {
            "sinif_idx": idx,
            "sinif_adi": self.classes[idx],
            "siniflar": self.classes,
            "olasiliklar": probs,
            "sinif_olasiliklari": sinif_olasiliklari,
            "dict_olasilik": {
                "insan_sesi": skor["insan_skoru"],
                "insan_toplam": skor["insan_toplam"],
                "arkaplan": skor["arkaplan"],
                "non_help_speech": skor["non_help_speech"],
                "environmental_noise": skor["environmental_noise"],
            },
            "en_yuksek_insan_sinif": skor["en_yuksek_insan_sinif"],
            "en_yuksek_insan_guven": skor["en_yuksek_insan_guven"],
            "arkaplan_baskin": skor["arkaplan_baskin"],
            "guven": float(probs[idx]),
            "onuc_ms": onuc_ms,
            "model_ms": model_ms,
            "toplam_ms": onuc_ms + model_ms,
            "provider": self.provider,
        }


class ImuModeli:
    """225 Hz 3 eksenli ivme -> (1, 3, 32, 32) SeismicNetTiny (2 sınıf) çıkarım sarmalayıcısı."""

    SINIFLAR = ("arka_plan", "darbe_vurus")

    def __init__(
        self,
        model_path: str | Path = "model/imu/seismic_net.onnx",
        frontend_config_path: str | Path = "model/imu/frontend_config.json",
        artifacts_dir: Optional[str | Path] = "model/imu/tidl_artifacts",
        warmup: bool = True,
    ) -> None:
        self.cfg = load_frontend_config(frontend_config_path)
        self.target_fs = int(self.cfg.get("fs", DEFAULT_FS))
        self.mode = str(self.cfg.get("mode", "full"))
        self.norm_stats = self.cfg.get("norm_stats")
        self.window_sec = float(self.cfg.get("window_sec", 2.0))

        self.sess, self.provider = _oturum_ac(model_path, artifacts_dir)
        self.input_name = self.sess.get_inputs()[0].name
        if warmup:
            self.sess.run(None, {self.input_name: np.zeros((1, 3, 32, 32), dtype=np.float32)})

    def tahmin_et(self, accel_xyz: np.ndarray, fs: Optional[int] = None) -> Dict[str, Any]:
        fs_in = int(fs) if fs is not None else self.target_fs
        t0 = time.perf_counter()
        feat = extract_features(
            accel_xyz,
            fs=fs_in,
            mode=self.mode,
            norm_stats=self.norm_stats,
            target_fs=self.target_fs,
            window_sec=self.window_sec,
        )
        t1 = time.perf_counter()
        logits = self.sess.run(None, {self.input_name: np.expand_dims(feat, axis=0)})[0][0]
        t2 = time.perf_counter()

        probs = _softmax(logits)
        idx = int(np.argmax(probs))
        return {
            "sinif_idx": idx,
            "sinif_adi": self.SINIFLAR[idx],
            "olasiliklar": probs,
            "olasilik_darbe": float(probs[1]),
            "guven": float(probs[idx]),
            "onuc_ms": (t1 - t0) * 1000.0,
            "model_ms": (t2 - t1) * 1000.0,
            "toplam_ms": (t2 - t0) * 1000.0,
            "provider": self.provider,
        }
