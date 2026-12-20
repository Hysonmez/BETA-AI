"""ONNX Runtime sarmalayıcı: önce TIDL, açık geri düşüş olarak CPU."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ozellik import indir, karele, log_mel

SINIFLAR = ("drone", "helikopter", "ucak", "arka-plan")
TIDL_ARTIFACT_ENV = "YARASA_TIDL_ARTIFACTS"
ORNEK_SR = 16000


class Siniflandirici:
    """ONNX sınıflandırıcısını sarar; `None` model dosyası yok demektir, çağıran geri düşer."""

    def __init__(self, model_yolu: str | Path | None = None):
        self.oturum = None
        self.girdi_adi = None
        self.saglayici = "yok"
        self.siniflar = list(SINIFLAR)
        if model_yolu and Path(model_yolu).is_file():
            self._yukle(Path(model_yolu))

    def _yukle(self, yol: Path) -> None:
        import onnxruntime as ort

        yan = yol.parent / "siniflar.txt"
        if yan.is_file():
            adlar = [satir.strip() for satir in yan.read_text(encoding="utf-8").splitlines()
                     if satir.strip()]
            if adlar:
                self.siniflar = adlar

        secenekler = ort.SessionOptions()
        secenekler.log_severity_level = 3
        saglayicilar = []
        # Canlı döngüde TIDL oturumu açıkken arecord akışı gelmiyor; aynı döngü
        # CPU'da çalışıyor (kartta ölçüldü, 2026-12-12). Canlı test için
        # YARASA_CPU=1, dosya değerlendirmesi varsayılan TIDL yolunu kullanır.
        zorla_cpu = os.environ.get("YARASA_CPU", "").strip().lower() in {"1", "true", "evet"}
        if not zorla_cpu and "TIDLExecutionProvider" in ort.get_available_providers():
            artefaktlar = yol.parent / "artifacts"
            if artefaktlar.is_dir():
                tidl_secenekleri = {
                    "artifacts_folder": str(artefaktlar.resolve()),
                    "tensor_bits": 8,
                }
                tidl_tools = os.environ.get("TIDL_TOOLS_PATH")
                if tidl_tools:
                    tidl_secenekleri["tidl_tools_path"] = tidl_tools
                # ORT 1.15'te TIDL seçenekleri sağlayıcı demetinde verilir;
                # session_config yolu bu sürümde okunmuyor ("artifacts_folder
                # must be provided" hatası, karta karşı ölçüldü 2026-12-12).
                saglayicilar.append(("TIDLExecutionProvider", tidl_secenekleri))
        saglayicilar.append("CPUExecutionProvider")
        try:
            self.oturum = ort.InferenceSession(str(yol), secenekler, providers=saglayicilar)
        except Exception:
            self.oturum = ort.InferenceSession(
                str(yol), secenekler, providers=["CPUExecutionProvider"]
            )
            self.saglayici = "CPUExecutionProvider"
        else:
            self.saglayici = self.oturum.get_providers()[0]
        self.girdi_adi = self.oturum.get_inputs()[0].name

    @property
    def hazir(self) -> bool:
        return self.oturum is not None

    def olasilik(self, x: np.ndarray, sr: int) -> np.ndarray:
        """Tek bir mono kayıt için sınıf olasılıkları."""
        x = indir(np.asarray(x, dtype=np.float32), sr, ORNEK_SR)
        ozellik = karele(log_mel(x, sample_rate=ORNEK_SR))
        girdi = ozellik[None, None, :, :].astype(np.float32)
        cikti = self.oturum.run(None, {self.girdi_adi: girdi})[0]
        skor = np.asarray(cikti, dtype=np.float32).reshape(-1)
        return _softmax(skor)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return (e / e.sum()).astype(np.float32)


def tidl_durumu() -> dict:
    """Runtime'ın hızlandırıcı durumu hakkında bildirdikleri."""
    try:
        import onnxruntime as ort
    except Exception as hata:  # pragma: no cover - yalnız ORT kurulu olmayan makinede
        return {"var": False, "hata": str(hata), "saglayicilar": []}
    saglayicilar = ort.get_available_providers()
    return {
        "var": True,
        "surum": ort.__version__,
        "saglayicilar": saglayicilar,
        "tidl": "TIDLExecutionProvider" in saglayicilar,
        "artifact_env": os.environ.get(TIDL_ARTIFACT_ENV),
    }
