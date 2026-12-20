"""Sis giderme: Fast DCP (karanlık kanal önseli + hızlı yönlendirilmiş filtre).

Parametreler eğitim verisindeki iyileştirilmiş karoları üretirken kullanılanlarla aynıdır.
Değiştirilirse veri seti yeniden üretilmeli ve model yeniden eğitilmelidir.
"""
import cv2
import numpy as np

PENCERE = 15
OMEGA = 0.85
T0 = 0.1
YARICAP = 60
EPS = 1e-3
ORNEKLEME = 4


def sis_gider(goruntu):
    """BGR uint8 -> BGR uint8. İletim haritası 1/4 ölçekte kestirilir."""
    h, w = goruntu.shape[:2]
    kucuk = cv2.resize(goruntu, (w // ORNEKLEME, h // ORNEKLEME), interpolation=cv2.INTER_AREA)
    kucuk = kucuk.astype(np.float32) * (1.0 / 255.0)
    k = max(3, int(round(PENCERE / ORNEKLEME)) | 1)
    cekirdek = np.ones((k, k), np.uint8)
    b, g, r = cv2.split(kucuk)
    karanlik = cv2.erode(cv2.min(cv2.min(b, g), r), cekirdek)

    # Atmosfer ışığı: karanlık kanalın en parlak %0,1'lik piksellerinin ortalaması
    n = max(1, karanlik.size // 1000)
    idx = np.argpartition(karanlik.ravel(), -n)[-n:]
    a = np.maximum(kucuk.reshape(-1, 3)[idx].mean(axis=0), 0.1)

    norm = cv2.min(cv2.min(b * float(1 / a[0]), g * float(1 / a[1])), r * float(1 / a[2]))
    t = 1.0 - OMEGA * cv2.erode(norm, cekirdek)

    kilavuz = cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY)
    boyut = (2 * max(1, YARICAP // ORNEKLEME) + 1,) * 2

    def ort(x):
        return cv2.boxFilter(x, -1, boyut)

    mk, mt = ort(kilavuz), ort(t)
    ca = (ort(kilavuz * t) - mk * mt) / (ort(kilavuz * kilavuz) - mk * mk + EPS)
    cb = mt - ca * mk
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    tam = cv2.resize(ort(ca), (w, h)) * gri + cv2.resize(ort(cb), (w, h))

    ters = 1.0 / np.clip(tam, T0, 1.0)
    a255 = (float(a[0]) * 255, float(a[1]) * 255, float(a[2]) * 255, 0.0)
    cikti = cv2.subtract(goruntu.astype(np.float32), a255)
    cikti = cv2.multiply(cikti, cv2.merge((ters, ters, ters)))
    return cv2.add(cikti, a255, dtype=cv2.CV_8U)
