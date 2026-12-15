"""Sentetik kusur üretimi (yalnızca numpy).

Kullanım yerleri (hiçbiri test setine dokunmaz, sızıntı yoktur):
  1. Eğitim sırasında izleme: doğrulama setindeki SAĞLAM görüntülere yapay leke/çizik eklenir ve
     modelin bunları ayırt edip etmediği AUROC ile izlenir (model seçimi test setine bakmadan yapılır).
  2. TIDL kalibrasyonu: kalibrasyon görüntülerinin bir kısmına yapay kusur eklenir; böylece INT8
     aralığı yalnızca sağlam görüntülerin küçük farklarına göre belirlenip kusurlarda doymaz.
  3. Boru hattı duman testi (duman_verisi.py).
"""

from __future__ import annotations

import numpy as np


def sentetik_kusur(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(H, W, 3) uint8 görüntüye rastgele bir leke, çizik ya da delik ekler."""
    h, w = rgb.shape[:2]
    cikti = rgb.astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = rng.uniform(0.2, 0.8) * h, rng.uniform(0.2, 0.8) * w
    aci = rng.uniform(0, np.pi)
    dy, dx = yy - cy, xx - cx
    u = dx * np.cos(aci) + dy * np.sin(aci)
    v = -dx * np.sin(aci) + dy * np.cos(aci)
    tur = rng.integers(3)
    if tur == 0:  # leke: yumuşak kenarlı elips, rastgele renk
        ru, rv = rng.uniform(0.03, 0.12) * w, rng.uniform(0.03, 0.12) * h
        mesafe = (u / ru) ** 2 + (v / rv) ** 2
        maske = np.clip(1.5 - mesafe, 0, 1)
        renk = rng.uniform(0, 255, 3)
        alfa = rng.uniform(0.35, 0.85)
    elif tur == 1:  # çizik / kesik: ince uzun dikdörtgen, koyu
        uzunluk, kalinlik = rng.uniform(0.15, 0.5) * w, rng.uniform(1.0, 4.0)
        maske = ((np.abs(v) <= kalinlik / 2) & (np.abs(u) <= uzunluk / 2)).astype(np.float32)
        renk = rng.uniform(0, 60, 3)
        alfa = rng.uniform(0.6, 1.0)
    else:  # delik: küçük koyu daire
        yaricap = rng.uniform(0.01, 0.03) * w
        maske = np.clip((yaricap - np.sqrt(dx ** 2 + dy ** 2)) / 1.5 + 0.5, 0, 1)
        renk = rng.uniform(0, 40, 3)
        alfa = 1.0
    maske = (maske * alfa)[..., None]
    cikti = cikti * (1 - maske) + renk[None, None, :] * maske
    return np.clip(cikti, 0, 255).astype(np.uint8)
