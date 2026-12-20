"""VisDrone2019-DET ek açıklamalarını okumak için ortak yardımcılar.

VisDrone satırı: bbox_left,bbox_top,bbox_width,bbox_height,score,object_category,truncation,occlusion
Kategoriler: 0 ignored regions, 1 pedestrian, 2 people, 3 bicycle, 4 car, 5 van, 6 truck,
7 tricycle, 8 awning-tricycle, 9 bus, 10 motor, 11 others.
Bu projede insan = pedestrian (1) + people (2). score = 0 ya da kategori 0 olan kutular
değerlendirme dışı (yok sayılan bölge) kabul edilir ve görüntüde griyle örtülür; böylece
model bu bölgelerdeki tespitler için cezalandırılmaz ya da ödüllendirilmez.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

INSAN_KATEGORILERI = {1, 2}
DOLGU_RENGI = (114, 114, 114)


def ek_aciklama_oku(yol: Path) -> tuple[list[list[float]], list[list[float]]]:
    """Dönüş: (insan kutuları [x, y, w, h], yok sayılan bölgeler [x, y, w, h])."""
    insanlar, yok_say = [], []
    for satir in yol.read_text().splitlines():
        p = [s for s in satir.strip().split(",") if s != ""]
        if len(p) < 6:
            continue
        x, y, w, h, skor, kat = (int(float(v)) for v in p[:6])
        if w <= 0 or h <= 0:
            continue
        if kat == 0 or skor == 0:
            yok_say.append([x, y, w, h])
        elif kat in INSAN_KATEGORILERI:
            insanlar.append([x, y, w, h])
    return insanlar, yok_say


def bolgeleri_ort(img: np.ndarray, bolgeler: list[list[float]]) -> np.ndarray:
    for x, y, w, h in bolgeler:
        cv2.rectangle(img, (int(x), int(y)), (int(x + w) - 1, int(y + h) - 1), DOLGU_RENGI, -1)
    return img


def bolme_klasorleri(kok: Path) -> tuple[Path, Path]:
    """VisDrone bölme klasöründen (ör. VisDrone2019-DET-train) images/ ve annotations/ döndürür."""
    goruntu, aciklama = kok / "images", kok / "annotations"
    if not goruntu.is_dir() or not aciklama.is_dir():
        raise SystemExit(f"{kok} altında images/ ve annotations/ bulunamadı")
    return goruntu, aciklama
