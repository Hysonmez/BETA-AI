"""Kart üzerinde saat okuma: model/saat.onnx'i hızlandırıcıda (TIDL) çalıştırır.

Hem değerlendirme (degerlendir.py, dosyadan) hem canlı uygulama (kamera) bu sınıfı kullanır;
ön işleme ikisinde de aynıdır (training/ortak.py: ortadan kare kırp, 224x224, RGB).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

TAKIM = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM / "training"))
from ortak import dakika_metin, on_isle, vektorden_dakika  # noqa: E402


class SaatOkuyucu:
    def __init__(self, model_klasoru: Path = TAKIM / "model", hizlandirici: bool = True):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        model = str(Path(model_klasoru) / "saat.onnx")
        artifacts = Path(model_klasoru) / "artifacts"
        saglayicilar = ort.get_available_providers()
        if hizlandirici and "TIDLExecutionProvider" in saglayicilar and artifacts.is_dir():
            self.oturum = ort.InferenceSession(
                model, so, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{"artifacts_folder": str(artifacts)}, {}])
            self.calistirici = "TIDL (C7x/MMA hızlandırıcı)"
        else:
            self.oturum = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
            self.calistirici = "CPU"
            if hizlandirici:
                print("UYARI: TIDLExecutionProvider ya da model/artifacts yok; CPU'da çalışılıyor", file=sys.stderr)
        self.girdi_adi = self.oturum.get_inputs()[0].name

    def ibreler(self, kare_rgb: np.ndarray) -> tuple[np.ndarray, float]:
        """224x224 RGB kare → (model çıktısı [sin,cos akrep, sin,cos yelkovan], çıkarım süresi ms)."""
        x = kare_rgb.transpose(2, 0, 1)[None].astype(np.float32)
        t0 = time.perf_counter()
        v = self.oturum.run(None, {self.girdi_adi: x})[0]
        return v[0], (time.perf_counter() - t0) * 1000

    def oku_hazir(self, kare_rgb: np.ndarray) -> tuple[float, float]:
        """224x224 RGB kare → (dakika 0-720, çıkarım süresi ms)."""
        v, ms = self.ibreler(kare_rgb)
        return float(vektorden_dakika(v[None])[0]), ms

    def oku(self, goruntu_bgr: np.ndarray) -> tuple[float, float]:
        """Kamera ya da dosyadan gelen BGR görüntü → (dakika, çıkarım süresi ms)."""
        return self.oku_hazir(on_isle(goruntu_bgr))


__all__ = ["SaatOkuyucu", "dakika_metin"]
