"""RGB görüntüden metrik derinlik tahmini (FastDepth, ONNX) ve derinlik metrikleri.

Ön işleme eğitimdekiyle aynıdır: görüntü ortadan 4:3 kırpılır, modelin giriş boyutuna (224x224)
küçültülür, RGB'ye çevrilip 0-1 aralığına ölçeklenir (ImageNet normalizasyonu yok). Çıkış metredir.
640x480 görüntü zaten 4:3 olduğu için kırpılmaz; daha geniş görüntülerde kırpma dışında kalan
pikseller 0 (tahmin yok) olur.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .ayarlar import ARTIFACT_DIZINI, EN_AZ_DERINLIK, EN_FAZLA_DERINLIK, MODEL_YOLU

log = logging.getLogger(__name__)

TIDL = "TIDLExecutionProvider"
CPU = "CPUExecutionProvider"


def kirpma_dilimi(yukseklik: int, genislik: int) -> tuple[slice, slice]:
    """Ortadan 4:3 kırpmanın (satır, sütun) dilimleri."""
    if genislik * 3 >= yukseklik * 4:
        g = round(yukseklik * 4 / 3)
        x = (genislik - g) // 2
        return slice(0, yukseklik), slice(x, x + g)
    y = round(genislik * 3 / 4)
    ust = (yukseklik - y) // 2
    return slice(ust, ust + y), slice(0, genislik)


class DerinlikTahmini:
    """Bir BGR görüntüden orijinal boyutta, metre cinsinden float32 derinlik üretir."""

    def __init__(self, model_yolu: Path | str = MODEL_YOLU,
                 artifact_dizini: Path | str | None = ARTIFACT_DIZINI,
                 cpu_zorla: bool = False) -> None:
        artifact = Path(artifact_dizini) if artifact_dizini is not None else None
        artifact_var = artifact is not None and artifact.is_dir() and any(artifact.iterdir())
        ayar = ort.SessionOptions()
        ayar.log_severity_level = 3
        saglayicilar, secenekler = [CPU], [{}]
        if not cpu_zorla and TIDL in ort.get_available_providers():
            if artifact_var:
                saglayicilar = [TIDL, CPU]
                secenekler = [{"artifacts_folder": str(artifact),
                               "debug_level": int(os.environ.get("TIDL_DEBUG", "0"))}, {}]
            else:
                log.warning("TIDL var ama artifact klasörü yok ya da boş (%s); CPU kullanılacak", artifact)
        try:
            self.oturum = ort.InferenceSession(str(model_yolu), sess_options=ayar,
                                               providers=saglayicilar, provider_options=secenekler)
        except Exception as hata:  # TIDL oturumu açılamazsa değerlendirme çökmesin, CPU'ya düşülsün
            if saglayicilar[0] != TIDL:
                raise
            log.error("TIDL oturumu açılamadı (%s); model CPU'da çalışacak", hata)
            self.oturum = ort.InferenceSession(str(model_yolu), sess_options=ayar, providers=[CPU])
        self.saglayici: str = self.oturum.get_providers()[0]
        giris = self.oturum.get_inputs()[0]
        sekil = list(giris.shape)
        if len(sekil) != 4 or sekil[1] != 3 or not all(isinstance(b, int) for b in sekil[2:]):
            raise ValueError(f"beklenmeyen giriş şekli {sekil}; sabit boyutlu [1, 3, Y, G] olmalı")
        self.giris_adi: str = giris.name
        self.cikis_adi: str = self.oturum.get_outputs()[0].name
        self.boyut: tuple[int, int] = (sekil[2], sekil[3])
        log.info("Derinlik modeli: %s, giriş %s, sağlayıcı %s", Path(model_yolu).name, self.boyut, self.saglayici)

    def on_isle(self, bgr: np.ndarray) -> np.ndarray:
        kucuk = cv2.resize(bgr[kirpma_dilimi(*bgr.shape[:2])], self.boyut[::-1], interpolation=cv2.INTER_LINEAR)
        x = cv2.cvtColor(kucuk, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def ham_cikarim(self, tensor: np.ndarray) -> np.ndarray:
        return self.oturum.run([self.cikis_adi], {self.giris_adi: tensor})[0]

    @staticmethod
    def son_isle(cikis: np.ndarray, boyut: tuple[int, int]) -> np.ndarray:
        d = np.squeeze(cikis).astype(np.float32)
        if d.ndim != 2:
            raise ValueError(f"beklenmeyen çıkış şekli {cikis.shape}; tek kanallı derinlik olmalı")
        satir, sutun = kirpma_dilimi(*boyut)
        tam = np.zeros(boyut, np.float32)
        tam[satir, sutun] = cv2.resize(d, (sutun.stop - sutun.start, satir.stop - satir.start),
                                       interpolation=cv2.INTER_LINEAR)
        return tam

    def tahmin(self, bgr: np.ndarray) -> np.ndarray:
        return self.son_isle(self.ham_cikarim(self.on_isle(bgr)), bgr.shape[:2])


def derinlik_metrikleri(tahmin_m: np.ndarray, gercek_m: np.ndarray, en_az: float = EN_AZ_DERINLIK,
                        en_fazla: float = EN_FAZLA_DERINLIK) -> dict[str, float] | None:
    """Tek karenin hataları; gerçek derinliği [en_az, en_fazla] dışındaki pikseller sayılmaz.

    Ölçek düzeltmesi (medyan hizalama) YAPILMAZ. Geçerli piksel yoksa None döner.
    """
    if tahmin_m.shape != gercek_m.shape:
        raise ValueError(f"boyutlar farklı: {tahmin_m.shape} ve {gercek_m.shape}")
    maske = np.isfinite(gercek_m) & (gercek_m >= en_az) & (gercek_m <= en_fazla)
    if not maske.any():
        return None
    g = gercek_m[maske].astype(np.float64)
    t = tahmin_m[maske].astype(np.float64)
    if not np.isfinite(t).all():
        raise ValueError("tahminde sonlu olmayan değer var")
    fark = np.abs(t - g)
    t_pozitif = np.maximum(t, 1e-6)
    oran = np.maximum(t_pozitif / g, g / t_pozitif)
    return {
        "rmse_m": float(np.sqrt(np.mean(fark**2))),
        "mae_m": float(fark.mean()),
        "abs_rel": float(np.mean(fark / g)),
        "delta1": float(np.mean(oran < 1.25)),
        "delta2": float(np.mean(oran < 1.25**2)),
        "delta3": float(np.mean(oran < 1.25**3)),
    }


def renklendir(derinlik_m: np.ndarray, en_fazla: float = 5.0) -> np.ndarray:
    """Derinliği turbo renk haritasıyla BGR'ye çevirir (0 = siyah, ölçüm/tahmin yok)."""
    renk = cv2.applyColorMap((np.clip(derinlik_m / en_fazla, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    renk[derinlik_m <= 0] = 0
    return renk
