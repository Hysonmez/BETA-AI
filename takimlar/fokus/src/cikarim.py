"""T3-GEM-O1 (TIDL) ve CPU uyumlu ONNX Runtime görsel özellik kodlayıcısı."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.on_isleme import goruntu_hazirla, l2_normalize


class GoruntuKodlayici:
    """ONNX öğrenci modelini TIDL NPU (varsa) veya CPU üzerinde çalıştırır."""

    def __init__(
        self,
        onnx_yolu: str | Path,
        artefakt_dizini: str | Path | None = None,
        sadece_cpu: bool = False,
        girdi_boyutu: int = 224,
        debug_level: int = 0,
    ) -> None:
        self.onnx_yolu = Path(onnx_yolu)
        if not self.onnx_yolu.is_file():
            raise FileNotFoundError(f"ONNX model dosyası bulunamadı: {self.onnx_yolu}")

        self.girdi_boyutu = girdi_boyutu
        self.artefakt_dizini = Path(artefakt_dizini) if artefakt_dizini else None

        mevcut_saglayicilar = ort.get_available_providers()
        artefakt_hazir = (
            self.artefakt_dizini is not None
            and self.artefakt_dizini.is_dir()
            and any(self.artefakt_dizini.iterdir())
        )

        oturum_secenekleri = ort.SessionOptions()
        oturum_secenekleri.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if (not sadece_cpu) and ("TIDLExecutionProvider" in mevcut_saglayicilar) and artefakt_hazir:
            saglayicilar = ["TIDLExecutionProvider", "CPUExecutionProvider"]
            secenekler = [
                {
                    "artifacts_folder": str(self.artefakt_dizini.resolve()),
                    "debug_level": debug_level,
                },
                {},
            ]
            self.oturum = ort.InferenceSession(
                str(self.onnx_yolu.resolve()),
                providers=saglayicilar,
                provider_options=secenekler,
                sess_options=oturum_secenekleri,
            )
            self.aktif_saglayici = "TIDLExecutionProvider"
        else:
            self.oturum = ort.InferenceSession(
                str(self.onnx_yolu.resolve()),
                providers=["CPUExecutionProvider"],
                sess_options=oturum_secenekleri,
            )
            self.aktif_saglayici = "CPUExecutionProvider"

        self.girdi_adi = self.oturum.get_inputs()[0].name
        self.cikti_adi = self.oturum.get_outputs()[0].name
        self.vektor_boyutu = int(self.oturum.get_outputs()[0].shape[-1])

    def isin(self, tekrar: int = 5) -> None:
        """İlk çağrı yükleme/önbellek maliyetini ölçümden ayırmak için ısınma turları."""
        sahte = np.zeros((1, 3, self.girdi_boyutu, self.girdi_boyutu), dtype=np.float32)
        for _ in range(tekrar):
            self.oturum.run([self.cikti_adi], {self.girdi_adi: sahte})

    def tensorden_kodla(self, girdi_tensoru: np.ndarray) -> tuple[np.ndarray, float]:
        """Hazır (1, 3, H, W) tensörden L2-normalize 1D birim vektör ve çıkarım süresi (ms) döndürür."""
        t0 = time.perf_counter()
        ham = self.oturum.run([self.cikti_adi], {self.girdi_adi: girdi_tensoru})[0]
        birim = l2_normalize(ham[0])
        gecikme_ms = (time.perf_counter() - t0) * 1000.0
        return birim, gecikme_ms

    def kodla(self, bgr_goruntu: np.ndarray) -> tuple[np.ndarray, float]:
        """BGR karesinden ön işleme + NPU/CPU çıkarımı + CPU L2-normu uygular."""
        t0 = time.perf_counter()
        tensor = goruntu_hazirla(bgr_goruntu, hedef_boyut=self.girdi_boyutu)
        ham = self.oturum.run([self.cikti_adi], {self.girdi_adi: tensor})[0]
        birim = l2_normalize(ham[0])
        gecikme_ms = (time.perf_counter() - t0) * 1000.0
        return birim, gecikme_ms
