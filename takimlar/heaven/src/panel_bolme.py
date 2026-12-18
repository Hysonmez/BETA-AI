"""Geniş çekim görüntüler için iki aşamalı analiz (DENEYSEL).

Aşama 1 - Panel bölgesini bulma: panel yüzeyleri mavi/koyu mavi tonlardadır; toprak,
          çimen, ağaç ve gökyüzü renk ve parlaklık kurallarıyla elenir. Küçük boşluklar
          (hücre aralıkları, çerçeve) morfolojik kapama ile doldurulur.
Aşama 2 - Kirlilik ölçümü: yalnızca panel maskesinin içindeki piksellerde toz/toprak
          renginde (kahve-bej, soluk) ya da kuş pisliği gibi beyaz lekeler sayılır.

Çıktı bir güç kaybı DEĞİLDİR: bu görüntüler için ölçülmüş etiket yoktur. "Görsel kirlilik
indeksi", panel alanının yüzde kaçında kir benzeri renk görüldüğünü söyler. Yakın çekim tek
panel görüntülerinde ise doğrulanmış CNN modeli güç kaybını tahmin eder.

Yalnızca numpy ve Pillow kullanır (kartta ek kurulum gerekmez).
"""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image, ImageFilter

ANALIZ_GENISLIGI = 384
KIRLI_ESIK = 1.0  # indeks bunun üstündeyse "temizlik önerilir (deneysel)"


def _hsv(img: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, s, v = (np.asarray(k, dtype=np.int16) for k in img.convert("HSV").split())
    return h, s, v  # Pillow: 0-255 ölçeği


def _morfoloji(maske: np.ndarray, boyut: int, islem: str) -> np.ndarray:
    m = Image.fromarray((maske * 255).astype(np.uint8))
    f = ImageFilter.MaxFilter(boyut) if islem == "genislet" else ImageFilter.MinFilter(boyut)
    return np.asarray(m.filter(f)) > 127


def _delikleri_doldur(maske: np.ndarray, en_fazla: int = 800) -> np.ndarray:
    """Maskenin dört yanı çevrili boşluklarını doldurur (kenardan ulaşılamayan arka plan)."""
    arka = ~maske
    erisilen = np.zeros_like(maske)
    erisilen[0, :], erisilen[-1, :], erisilen[:, 0], erisilen[:, -1] = (
        arka[0, :], arka[-1, :], arka[:, 0], arka[:, -1])
    for _ in range(en_fazla):
        yeni = _morfoloji(erisilen, 3, "genislet") & arka
        if np.array_equal(yeni, erisilen):
            break
        erisilen = yeni
    return maske | (arka & ~erisilen)


def analiz(goruntu: np.ndarray) -> dict:
    """goruntu: HxWx3 RGB uint8 (herhangi bir boyut)."""
    img = Image.fromarray(goruntu)
    oran = ANALIZ_GENISLIGI / max(img.size)
    if oran < 1:
        img = img.resize((round(img.width * oran), round(img.height * oran)), Image.BILINEAR)
    h, s, v = _hsv(img)

    # Aşama 1: panel yüzeyi = mavi tonlu (yaklaşık 190-250 derece) ve yeterince doygun ya da
    # koyu-soğuk tonlu; toprak (sıcak tonlar), bitki (yeşil) ve gölge (çok koyu) dışarıda kalır.
    mavi = (h >= 135) & (h <= 180) & (s >= 35) & (v >= 45)
    cekirdek = _morfoloji(_morfoloji(mavi, 3, "daralt"), 3, "genislet")      # gürültüyü sil
    panel = _morfoloji(_morfoloji(cekirdek, 5, "genislet"), 5, "daralt")     # aralıkları doldur
    panel = _delikleri_doldur(panel)                                          # tozlu yamalar dahil
    panel_orani = float(panel.mean())

    # Aşama 2: panel içinde kir benzeri pikseller
    toz = (h >= 8) & (h <= 40) & (s >= 30) & (s <= 170) & (v >= 70)          # kahve-bej
    leke = (s <= 30) & (v >= 215)                                              # beyaz leke
    cerceve = _morfoloji(~cekirdek, 3, "daralt") & panel                       # ince çizgiler değil
    kirli = panel & (toz | (leke & cerceve))
    indeks = float(kirli.sum() / max(panel.sum(), 1) * 100)

    # Görselleştirme: panel mavi çerçeve, kirli pikseller kırmızı
    rgb = np.asarray(img.convert("RGB")).astype(np.float32)
    ust = rgb.copy()
    ust[~panel] *= 0.35
    ust[kirli] = 0.4 * ust[kirli] + 0.6 * np.array([230, 60, 60])
    kenar = panel & ~_morfoloji(panel, 3, "daralt")
    ust[kenar] = [80, 160, 255]
    tampon = io.BytesIO()
    Image.fromarray(ust.clip(0, 255).astype(np.uint8)).save(tampon, format="JPEG", quality=85)

    return {
        "panel_orani": round(panel_orani * 100, 1),
        "kirlilik_indeksi": round(indeks, 1),
        "karar": panel_orani >= 0.03 and indeks >= KIRLI_ESIK,
        "panel_bulundu": panel_orani >= 0.03,
        "gorsel": base64.b64encode(tampon.getvalue()).decode(),
    }
