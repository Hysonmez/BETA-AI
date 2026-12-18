"""Eğitimde ve kartta ortak kullanılan ön işleme.

Model girdisi: 1x3x192x192, float32, 0-255 aralığında RGB.
Normalizasyon (ImageNet ortalama/std) modelin içine gömülüdür; bu yüzden kartta
yalnızca boyutlandırma ve eksen düzenlemesi yapılır.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

GIRIS_BOYUTU = 192  # DeepSolarEye görüntüleri 192x192


def goruntu_oku(yol: str | Path) -> np.ndarray:
    """Görüntüyü RGB uint8 HxWx3 olarak okur, gerekirse 192x192'ye boyutlandırır."""
    with Image.open(yol) as img:
        img = img.convert("RGB")
        if img.size != (GIRIS_BOYUTU, GIRIS_BOYUTU):
            img = img.resize((GIRIS_BOYUTU, GIRIS_BOYUTU), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


def tensore_cevir(goruntu: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 -> 1x3xHxW float32 (0-255)."""
    return np.ascontiguousarray(goruntu.transpose(2, 0, 1)[None].astype(np.float32))
