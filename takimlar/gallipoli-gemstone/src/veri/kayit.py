"""Kendi D435i kayıtlarımızın (src/kaydet.py çıktısı) okuyucusu. pyrealsense2 gerekmez.

Biçim:
  <seqNN>/
    renk/seqNN_000123.png        BGR8, renge hizalı
    derinlik/seqNN_000123.png    16 bit, milimetre (değer * depth_scale = metre)
    zaman.csv                    başlık: kare,zaman,renk,derinlik (zaman saniye, cihaz saati)
    imu.csv                      başlık: zaman,tur,x,y,z (tur: gyro rad/s | accel m/s^2)
    kalibrasyon.json             fx, fy, cx, cy, genislik, yukseklik, depth_scale
    gt.txt                       İSTEĞE BAĞLI, TUM biçiminde gerçek yörünge (ATE için)
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from ..geometri import tum_oku
from . import IcParametreler, Kare

log = logging.getLogger(__name__)


def kalibrasyon_oku(yol: Path) -> IcParametreler:
    k = json.loads(yol.read_text(encoding="utf-8"))
    return IcParametreler(float(k["fx"]), float(k["fy"]), float(k["cx"]), float(k["cy"]),
                          int(k["genislik"]), int(k["yukseklik"]), float(k["depth_scale"]))


class KayitSekansi:
    """src/kaydet.py ile kaydedilmiş bir sekansı okur."""

    def __init__(self, dizin: Path | str, adim: int = 1) -> None:
        self.dizin = Path(dizin)
        self.ic = kalibrasyon_oku(self.dizin / "kalibrasyon.json")
        with open(self.dizin / "zaman.csv", newline="", encoding="utf-8") as dosya:
            satirlar = list(csv.DictReader(dosya))
        self._satirlar = satirlar[:: max(1, adim)]

    def __len__(self) -> int:
        return len(self._satirlar)

    def kareler(self) -> Iterator[Kare]:
        for s in self._satirlar:
            renk = cv2.imread(str(self.dizin / s["renk"]), cv2.IMREAD_COLOR)
            ham = cv2.imread(str(self.dizin / s["derinlik"]), cv2.IMREAD_UNCHANGED)
            if renk is None or ham is None:
                log.warning("Okunamayan kare atlandı: %s", s["renk"])
                continue
            yield Kare(float(s["zaman"]), renk, ham.astype(np.float32) * np.float32(self.ic.derinlik_olcegi),
                       Path(s["renk"]).stem)

    def gercek_yorunge(self) -> tuple[np.ndarray, np.ndarray] | None:
        yol = self.dizin / "gt.txt"
        return tum_oku(yol) if yol.is_file() else None

    def imu(self) -> np.ndarray | None:
        """(N, 5) [zaman, tur(0 gyro, 1 accel), x, y, z] ya da None."""
        yol = self.dizin / "imu.csv"
        if not yol.is_file():
            return None
        with open(yol, newline="", encoding="utf-8") as dosya:
            satirlar = [[float(r["zaman"]), 0.0 if r["tur"] == "gyro" else 1.0, float(r["x"]), float(r["y"]), float(r["z"])]
                        for r in csv.DictReader(dosya)]
        return np.array(satirlar).reshape(-1, 5)
