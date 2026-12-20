"""Yapay PCB kusurları (ablasyon c): çizik, leke, eksik parça benzeri yama.

Yalnız normal eğitim görüntüsünden üretilir; gerçek anomali görüntüsü kullanılmaz (yöntem denetimsiz kalır).
Dönüş: (bozuk uint8 HxWx3, maske HxW {0,1}).
"""
from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _cizik(img: Image.Image, maske: Image.Image) -> None:
    w, h = img.size
    d, dm = ImageDraw.Draw(img), ImageDraw.Draw(maske)
    x0, y0 = random.randint(0, w - 1), random.randint(0, h - 1)
    noktalar = [(x0, y0)]
    for _ in range(random.randint(1, 3)):
        x0 = int(np.clip(x0 + random.randint(-60, 60), 0, w - 1))
        y0 = int(np.clip(y0 + random.randint(-60, 60), 0, h - 1))
        noktalar.append((x0, y0))
    renk = tuple(random.randint(0, 255) for _ in range(3))
    kalinlik = random.randint(1, 4)
    d.line(noktalar, fill=renk, width=kalinlik)
    dm.line(noktalar, fill=1, width=kalinlik + 2)


def _leke(img: Image.Image, maske: Image.Image) -> None:
    w, h = img.size
    r = random.randint(4, 24)
    cx, cy = random.randint(r, w - r), random.randint(r, h - r)
    katman = Image.new("L", img.size, 0)
    ImageDraw.Draw(katman).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    katman = katman.filter(ImageFilter.GaussianBlur(r / 3))
    renk = Image.new("RGB", img.size, tuple(random.randint(0, 255) for _ in range(3)))
    alfa = katman.point(lambda v: int(v * random.uniform(0.5, 0.9)))
    img.paste(renk, (0, 0), alfa)
    maske.paste(1, (0, 0), katman.point(lambda v: 255 if v > 64 else 0))


def _yama(img: Image.Image, maske: Image.Image) -> None:
    """Görüntünün başka bir yerinden kesilmiş yama (yanlış yerde bileşen / eksik parça benzeri)."""
    w, h = img.size
    pw, ph = random.randint(10, 40), random.randint(10, 40)
    sx, sy = random.randint(0, w - pw), random.randint(0, h - ph)
    tx, ty = random.randint(0, w - pw), random.randint(0, h - ph)
    yama = img.crop((sx, sy, sx + pw, sy + ph)).rotate(random.choice([90, 180, 270]), expand=False)
    img.paste(yama, (tx, ty))
    ImageDraw.Draw(maske).rectangle([tx, ty, tx + pw - 1, ty + ph - 1], fill=1)


class SentetikKusur:
    def __init__(self, olasilik: float = 1.0):
        self.olasilik = olasilik

    def __call__(self, dizi: np.ndarray):
        img = Image.fromarray(dizi.copy())
        maske = Image.new("L", img.size, 0)
        if random.random() < self.olasilik:
            for _ in range(random.randint(1, 2)):
                random.choice((_cizik, _leke, _yama))(img, maske)
        return np.asarray(img), (np.asarray(maske) > 0).astype(np.uint8)
