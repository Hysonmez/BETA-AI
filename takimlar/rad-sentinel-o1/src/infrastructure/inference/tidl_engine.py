"""Deneysel O1 bağdaştırıcısı. Gerçek kartta ve bu modelde doğrulanmadı."""

from contextlib import redirect_stdout
from math import isfinite
from numbers import Real
from pathlib import Path
import re
import sys

import numpy as np
import onnxruntime as ort

from .contract import (
    CPU_PROVIDER, DEFAULT_ARTIFACTS, METADATA, MODEL, PREPROCESSING, ROOT, TIDL_PROVIDER,
)
from .onnx_engine import OnnxEngine
from .platform_info import detect_platform


def check_artifacts(directory: Path) -> None:
    """Yalnız ön koşul. Derleme uyumluluğunu ve alt graf yerleşimini SDK doğrular."""
    if not directory.is_dir():
        raise FileNotFoundError("TIDL artifact dizini bulunamadı.")
    if not any(
        p.is_file() and not p.is_symlink() and p.stat().st_size > 0
        for p in directory.glob("*.bin")
    ):
        raise ValueError("TIDL artifact dizininde boş olmayan derlenmiş .bin dosyası yok.")


def _check_session(session: ort.InferenceSession) -> None:
    actual = tuple(session.get_providers())
    if actual != (TIDL_PROVIDER, CPU_PROVIDER):
        raise RuntimeError(f"TIDL oturumu doğrulanamadı. Gerçek sağlayıcılar {actual}.")


def _subgraph_timings(counters: dict) -> dict:
    """TI 11.0 örneğindeki geçerli zaman çiftlerini ayırır. Hız kazanımı ölçmez."""
    timings = {}
    for key, start in counters.items():
        if not isinstance(key, str) or not re.fullmatch(r"ts:subgraph_[0-9]+_proc_start", key):
            continue
        end = counters.get(key.removesuffix("_start") + "_end")
        if all(isinstance(t, Real) and not isinstance(t, bool) and isfinite(t) for t in (start, end)):
            if end > start >= 0:
                timings[key] = (start, end)
    return timings


class TidlEngine(OnnxEngine):
    """TIDL açıkça istenirse CPU'ya tam geçişi veya kanıtsız sonucu kabul etmez."""

    requested_provider = TIDL_PROVIDER
    experimental = True

    def __init__(
        self, root: Path = ROOT, *, model_path: Path = MODEL,
        metadata_path: Path = METADATA, preprocessing_path: Path = PREPROCESSING,
        artifacts_path: Path = DEFAULT_ARTIFACTS,
    ) -> None:
        self._artifacts = root / artifacts_path
        self.timed_subgraphs = 0
        self._previous_timings = {}
        super().__init__(root, model_path=model_path, metadata_path=metadata_path,
                         preprocessing_path=preprocessing_path)

    def _create_session(self, path: Path, payload: bytes) -> ort.InferenceSession:
        available = tuple(ort.get_available_providers())
        device = detect_platform()
        if not device["is_o1"] or not {TIDL_PROVIDER, CPU_PROVIDER}.issubset(available):
            raise RuntimeError(
                f"{TIDL_PROVIDER} istendi. O1 ve iki sağlayıcı gerekli. "
                f"Ortam {device['environment']}, kullanılabilir sağlayıcılar {available}. "
                "Oturum açılmadı. CPU'ya geçilmedi."
            )
        check_artifacts(self._artifacts)
        # TI'nin 11_00_06_00 ORT örneği hedefte model yolunu ve artifact dizinini alır.
        # ORT'nin Python katmanındaki yeniden deneme tanıları JSONL çıktısına karışmasın.
        with redirect_stdout(sys.stderr):
            session = ort.InferenceSession(
                str(path), providers=[TIDL_PROVIDER, CPU_PROVIDER],
                provider_options=[{"artifacts_folder": str(self._artifacts)}, {}],
            )
        _check_session(session)
        # ORT'nin tüm oturumu CPU ile yeniden denemesi ile TI'nin graf bölmesi ayrıdır.
        if not callable(getattr(session, "disable_fallback", None)):
            raise RuntimeError(f"ORT otomatik geçişi kapatılamıyor. Sağlayıcılar {session.get_providers()}.")
        session.disable_fallback()
        if not callable(getattr(session, "get_TI_benchmark_data", None)):
            raise RuntimeError(f"TI alt graf sayaçları yok. Sağlayıcılar {session.get_providers()}.")
        return session

    def predict_logits(self, x: np.ndarray) -> np.ndarray:
        self.timed_subgraphs = 0
        _check_session(self._session)
        logits = super().predict_logits(x)
        _check_session(self._session)
        timings = _subgraph_timings(self._session.get_TI_benchmark_data() or {})
        self.timed_subgraphs = sum(self._previous_timings.get(k) != v for k, v in timings.items())
        if not self.timed_subgraphs:
            raise RuntimeError(
                f"Yeni ve pozitif TI alt graf işlem süresi doğrulanamadı. Sağlayıcılar {self.providers}."
            )
        self._previous_timings.update(timings)
        return logits
