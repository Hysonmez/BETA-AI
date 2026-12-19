"""SENTETİK panel ve vuruş sesi üretici — yalnızca boru hattını uçtan uca denemek içindir.
Gerçek veri DEĞİLDİR; README'de ya da sonuc.json'da raporlanan hiçbir metrik bununla hesaplanmaz.

    python src/sentetik.py --cikti /gecici/veri_sentetik --panel 6 --vurus 4
"""
import argparse
import os

import numpy as np

from onisleme import SR
from veri import IZGARA, ad, harita_yaz, yaz

SURE = int(0.7 * SR)


def vurus(sinif, rng, panel_kayma=1.0):
    t = np.arange(SURE) / SR
    if sinif == 0:    # tok, uzun sönüm
        f, tau = rng.uniform(1800, 2400) * panel_kayma, rng.uniform(0.06, 0.12)
        x = np.sin(2 * np.pi * f * t) * np.exp(-t / tau) + 0.3 * np.sin(2 * np.pi * 2.7 * f * t) * np.exp(-t / tau / 2)
    elif sinif == 1:  # boğuk, kısa, düşük frekans
        f, tau = rng.uniform(600, 1100) * panel_kayma, rng.uniform(0.01, 0.03)
        x = np.sin(2 * np.pi * f * t) * np.exp(-t / tau)
    else:             # düzensiz karışım (çatlak + ezilme)
        x = sum(np.sin(2 * np.pi * rng.uniform(500, 5000) * t + rng.uniform(0, 6)) *
                np.exp(-t / rng.uniform(0.005, 0.05)) for _ in range(5))
        x = x + 0.3 * rng.standard_normal(len(t)) * np.exp(-t / 0.02)
    return (x * rng.uniform(0.5, 1.0)).astype(np.float32)


def kayit(sinif, rng, panel_kayma=1.0):
    """Vuruş öncesi 50-150 ms sessizlik + vuruş + ortam gürültüsü (gerçek kayıt gibi)."""
    on = int(rng.uniform(0.05, 0.15) * SR)
    x = np.concatenate([np.zeros(on, np.float32), vurus(sinif, rng, panel_kayma)])
    x = x / np.abs(x).max() * rng.uniform(0.3, 0.8)
    return (x + rng.uniform(0.001, 0.01) * rng.standard_normal(len(x))).astype(np.float32)


def rastgele_harita(rng, saglam=False):
    h = np.zeros((IZGARA, IZGARA), dtype=int)
    if saglam:
        return h
    for sinif, adet in ((1, rng.integers(2, 4)), (2, rng.integers(1, 3))):
        for _ in range(adet):
            r, c = rng.integers(0, IZGARA - 1, size=2)
            boy = rng.integers(1, 3)
            h[r:r + boy, c:c + boy] = sinif
    # hasar sınırındaki birkaç hücre "belirsiz"
    for r, c in zip(*np.nonzero(h > 0)):
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < IZGARA and 0 <= cc < IZGARA and h[rr, cc] == 0 and rng.random() < 0.15:
                h[rr, cc] = -1
    return h


def panel_yaz(cikti, panel_sayisi=6, vurus_sayisi=4, tohum=0):
    rng = np.random.default_rng(tohum)
    for p in range(1, panel_sayisi + 1):
        h = rastgele_harita(rng, saglam=(p == 1))
        harita_yaz(os.path.join(cikti, "hasar_haritalari", f"panel{p}.csv"), h)
        kayma = rng.uniform(0.92, 1.08)   # her panelin kendine özgü rezonansı
        for r in range(IZGARA):
            for c in range(IZGARA):
                gercek = h[r, c] if h[r, c] >= 0 else rng.choice([0, 1])
                for v in range(1, vurus_sayisi + 1):
                    yaz(os.path.join(cikti, "kayitlar", f"panel{p}", ad(p, r, c, v)), kayit(gercek, rng, kayma))
    print(f"{panel_sayisi} sentetik panel yazıldı: {os.path.abspath(cikti)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--panel", type=int, default=6)
    ap.add_argument("--vurus", type=int, default=4)
    ap.add_argument("--tohum", type=int, default=0)
    a = ap.parse_args()
    panel_yaz(a.cikti, a.panel, a.vurus, a.tohum)
