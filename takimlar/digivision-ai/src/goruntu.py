"""Görüntü okuma/küçültme: OpenCV varsa onu, yoksa Pillow'u kullanır.

Referans kart imajında OpenCV'nin hazır gelip gelmediği kesin olmadığı için
değerlendirme yolu iki kütüphaneyle de çalışır. Dizi biçimi her iki yolda da BGR uint8.
"""
import numpy as np

try:
    import cv2
    ARKA = 'opencv'
except ImportError:  # pragma: no cover - kartta OpenCV yoksa
    cv2 = None
    from PIL import Image
    ARKA = 'pillow'


def oku(yol):
    if cv2 is not None:
        return cv2.imread(yol, cv2.IMREAD_COLOR)
    with Image.open(yol) as im:
        return np.ascontiguousarray(np.asarray(im.convert('RGB'))[:, :, ::-1])


def boyutla(bgr, genislik, yukseklik):
    if cv2 is not None:
        return cv2.resize(bgr, (genislik, yukseklik), interpolation=cv2.INTER_LINEAR)
    im = Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1]))
    return np.asarray(im.resize((genislik, yukseklik), Image.BILINEAR))[:, :, ::-1]
