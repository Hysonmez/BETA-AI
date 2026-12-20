"""Ortak çıkarım ve karar kodu (kart üzerinde çalışır).

Model: MobileNetV2-UNet, giriş 1x3x256x256 (RGB, ImageNet normalizasyonu), çıkış 1x3x256x256 logit.
Sınıflar: 0=GUVENLI, 1=RISKLI, 2=ENGEL.
TIDL derleme çıktıları (model/tidl/) varsa TIDLExecutionProvider ile hızlandırıcıda,
yoksa CPUExecutionProvider ile çalışır. Hangisinin kullanıldığı `Segmentor.saglayici`'da yazar.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

SINIFLAR = ["GUVENLI", "RISKLI", "ENGEL"]
BOYUT = 256
ORT = np.array([0.485, 0.456, 0.406], dtype=np.float32)
SS = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RENKLER = np.array([[40, 200, 40], [240, 200, 0], [220, 30, 30]], dtype=np.uint8)  # RGB
KOK = Path(__file__).resolve().parent.parent

try:
    import cv2  # type: ignore
except ImportError:  # OpenCV yoksa Pillow ile devam
    cv2 = None
    from PIL import Image


# ------------------------------------------------------------------ görüntü yardımcıları
def goruntu_oku(yol) -> np.ndarray:
    """RGB uint8 HxWx3 döndürür."""
    if cv2 is not None:
        g = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        if g is None:
            raise FileNotFoundError(yol)
        return cv2.cvtColor(g, cv2.COLOR_BGR2RGB)
    return np.array(Image.open(yol).convert("RGB"))


def maske_oku(yol) -> np.ndarray:
    if cv2 is not None:
        m = cv2.imread(str(yol), cv2.IMREAD_UNCHANGED)
        return m if m.ndim == 2 else m[..., 0]
    return np.array(Image.open(yol))


def yeniden_boyutla(dizi: np.ndarray, gen: int, yuk: int, en_yakin: bool = False) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(dizi, (gen, yuk), interpolation=cv2.INTER_NEAREST if en_yakin else cv2.INTER_LINEAR)
    im = Image.fromarray(dizi)
    return np.array(im.resize((gen, yuk), Image.NEAREST if en_yakin else Image.BILINEAR))


# ------------------------------------------------------------------ model
def _tidl_dizini() -> Path | None:
    d = Path(os.environ.get("TASIA_TIDL_DIZINI", KOK / "model" / "tidl"))
    return d if d.is_dir() and any(d.iterdir()) else None


class Segmentor:
    def __init__(self, model_yolu: str | Path | None = None, cpu_zorla: bool = False):
        model_yolu = str(model_yolu or KOK / "model" / "model.onnx")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        tidl = None if cpu_zorla else _tidl_dizini()
        self.saglayici = "CPU"
        if tidl is not None and "TIDLExecutionProvider" in ort.get_available_providers():
            try:
                self.oturum = ort.InferenceSession(
                    model_yolu,
                    providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                    provider_options=[{"artifacts_folder": str(tidl), "debug_level": 0}, {}],
                    sess_options=so,
                )
                self.saglayici = "TIDL"
            except Exception as hata:  # derleme çıktısı uyumsuzsa CPU'ya düş
                print(f"[uyari] TIDL açılamadı, CPU kullanılıyor: {hata}")
        if self.saglayici == "CPU":
            self.oturum = ort.InferenceSession(model_yolu, providers=["CPUExecutionProvider"])
        self.girdi = self.oturum.get_inputs()[0].name

    @staticmethod
    def on_isle(rgb: np.ndarray) -> np.ndarray:
        x = yeniden_boyutla(rgb, BOYUT, BOYUT).astype(np.float32) / 255.0
        x = (x - ORT) / SS
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def tahmin(self, rgb: np.ndarray) -> np.ndarray:
        """BOYUTxBOYUT sınıf haritası (uint8) döndürür."""
        logit = self.oturum.run(None, {self.girdi: self.on_isle(rgb)})[0]
        return logit[0].argmax(0).astype(np.uint8)


# ------------------------------------------------------------------ geçiş kararı
# Görüntünün alt yarısı (rover'ın önündeki zemin) sol/orta/sağ şeritlere bölünür.
# Şerit maliyeti = ENGEL oranı * 1.0 + RISKLI oranı * 0.35; yakın satırların ağırlığı daha yüksek.
# En düşük maliyetli şerit seçilir (eşitlikte orta). Tüm şeritlerde maliyet eşiği aşılırsa DUR.
SERITLER = ["SOL", "ORTA", "SAG"]
AGIRLIK = {0: 0.0, 1: 0.35, 2: 1.0}
DUR_ESIGI = 0.30
ENGEL_ESIGI = 0.15  # şeritteki ENGEL oranı bunu aşarsa o şerit kapalı


def karar_ver(harita: np.ndarray) -> tuple[str, list[float]]:
    h, w = harita.shape
    alt = harita[h // 2:]
    satir_agirlik = np.linspace(0.5, 1.5, alt.shape[0], dtype=np.float32)[:, None]
    maliyet_haritasi = np.vectorize(AGIRLIK.get)(alt).astype(np.float32) * satir_agirlik
    engel = (alt == 2).astype(np.float32) * satir_agirlik
    maliyetler, kapali = [], []
    for i in range(3):
        a, b = i * w // 3, (i + 1) * w // 3
        toplam = satir_agirlik.sum() * (b - a)
        maliyetler.append(float(maliyet_haritasi[:, a:b].sum() / toplam))
        kapali.append(float(engel[:, a:b].sum() / toplam) > ENGEL_ESIGI)
    adaylar = [i for i in range(3) if not kapali[i] and maliyetler[i] <= DUR_ESIGI]
    if not adaylar:
        return "DUR", maliyetler
    en_iyi = min(adaylar, key=lambda i: (round(maliyetler[i], 3), i != 1))
    return SERITLER[en_iyi], maliyetler


def bindir(rgb: np.ndarray, harita: np.ndarray, karar: str, maliyetler: list[float], ek: str = "") -> np.ndarray:
    """Segmentasyon ve kararı görüntünün üzerine çizer (RGB döner)."""
    h, w = rgb.shape[:2]
    renk = yeniden_boyutla(RENKLER[harita], w, h, en_yakin=True)
    cikti = (rgb.astype(np.float32) * 0.55 + renk.astype(np.float32) * 0.45).astype(np.uint8)
    if cv2 is None:
        return cikti
    bgr = cv2.cvtColor(cikti, cv2.COLOR_RGB2BGR)
    for i in (1, 2):
        cv2.line(bgr, (i * w // 3, h // 2), (i * w // 3, h), (255, 255, 255), 1)
    cv2.line(bgr, (0, h // 2), (w, h // 2), (255, 255, 255), 1)
    for i, m in enumerate(maliyetler):
        cv2.putText(bgr, f"{m:.2f}", (i * w // 3 + 8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    renk_k = (0, 0, 255) if karar == "DUR" else (0, 255, 0)
    cv2.rectangle(bgr, (0, 0), (w, 44), (0, 0, 0), -1)
    cv2.putText(bgr, f"KARAR: {karar}  {ek}", (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, renk_k, 2)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
