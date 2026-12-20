"""Eğitim, derleme ve kartta çıkarımın paylaştığı yardımcılar (yalnızca numpy + OpenCV)."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

BOYUT = 224  # model girdisi: 1x3x224x224, RGB, 0-255 (normalizasyon modelin içinde)


def on_isle(img_bgr: np.ndarray) -> np.ndarray:
    """Kamera/fotoğraf karesini modele hazırlar: ortadan kare kırp, 224'e küçült, RGB."""
    h, w = img_bgr.shape[:2]
    k = min(h, w)
    y, x = (h - k) // 2, (w - k) // 2
    return cv2.resize(img_bgr[y:y + k, x:x + k], (BOYUT, BOYUT), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()


def acilardan_dakika(akrep_derece: float, yelkovan_derece: float) -> float:
    """İki ibre açısından saati (0-720 dakika) çözer; akrebin kaba konumunu yelkovanla düzeltir."""
    m = (yelkovan_derece % 360.0) / 360.0 * 60.0
    t_akrep = (akrep_derece % 360.0) / 360.0 * 720.0
    h = round((t_akrep - m) / 60.0) % 12
    return (h * 60.0 + m) % 720.0


def vektorden_dakika(v: np.ndarray) -> np.ndarray:
    """Model çıktısı (N x 4: sin/cos akrep, sin/cos yelkovan) -> dakika (N,)."""
    akrep = np.degrees(np.arctan2(v[:, 0], v[:, 1]))
    yelkovan = np.degrees(np.arctan2(v[:, 2], v[:, 3]))
    return np.array([acilardan_dakika(a, y) for a, y in zip(akrep, yelkovan)])


def dairesel_hata(t1, t2, periyot: float = 720.0):
    """İki saat arasındaki en kısa fark (dakika)."""
    d = np.abs(np.asarray(t1, dtype=np.float64) - np.asarray(t2, dtype=np.float64)) % periyot
    return np.minimum(d, periyot - d)


def dakika_metin(t: float) -> str:
    h, m = divmod(int(round(t)) % 720, 60)
    return f"{h or 12:02d}:{m:02d}"


def etiket_satirlari(klasor: Path) -> list[tuple[Path, float]]:
    """Regresyon test seti biçimi: etiketler.csv (dosya_adi,deger) + görüntüler ornekler/ altında
    (yarışmanın resmî biçimi) ya da doğrudan klasörde. deger = 12:00'dan itibaren dakika."""
    klasor = Path(klasor)
    taban = klasor / "ornekler" if (klasor / "ornekler").is_dir() else klasor
    with open(klasor / "etiketler.csv", newline="", encoding="utf-8") as f:
        return [(taban / s["dosya_adi"], float(s["deger"])) for s in csv.DictReader(f)]


def etiketli_kume(klasor: Path) -> list[tuple[np.ndarray, float]]:
    """etiket_satirlari'ndaki görüntüleri okuyup modele hazırlar (okunamayanlar atlanır)."""
    ornekler = []
    for yol, deger in etiket_satirlari(klasor):
        img = cv2.imread(str(yol))
        if img is not None:
            ornekler.append((on_isle(img), deger))
    return ornekler
