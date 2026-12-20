"""Pozlu derinlik karelerinden seyrek 3B voksel harita ve 2B engel (occupancy) haritası.

Voksel harita seyrek tutulur: sıralı int64 voksel anahtarları + gözlem sayıları. Her kare vektörize
işlenir; Python döngüsü yoktur.

Dünya çerçevesi ilk kameranın çerçevesidir (y aşağı); ilk karede kameranın yatay baktığı varsayılır.
Zemin yüksekliği, kameranın altındaki voksellerin en yoğun olduğu katmandan bulunur. Grid x-z düzlemindedir:
  - zemin katmanındaki vokseller -> boş (254)
  - zeminin [engel_alt, engel_ust] üstündeki vokseller -> dolu (0)
  - bilinmeyen -> 205 (ROS map_server kuralı)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .veri import IcParametreler

_BIT = 20  # 3 x 20 = 60 bit
_KAYMA = 1 << (_BIT - 1)
_MASKE = (1 << _BIT) - 1
BOS, DOLU, BILINMEYEN = 254, 0, 205


def _paketle(ijk: np.ndarray) -> np.ndarray:
    k = ijk.astype(np.int64) + _KAYMA
    return (k[:, 0] << (2 * _BIT)) | (k[:, 1] << _BIT) | k[:, 2]


def _ac(anahtar: np.ndarray) -> np.ndarray:
    return np.stack([(anahtar >> (2 * _BIT)) & _MASKE, (anahtar >> _BIT) & _MASKE, anahtar & _MASKE], 1) - _KAYMA


@dataclass
class FuzyonAyar:
    voksel: float = 0.05  # metre
    adim_px: int = 4  # her kaçıncı piksel kullanılsın (640x480 -> 160x120 nokta)
    en_az_derinlik: float = 0.2
    en_fazla_derinlik: float = 4.0
    en_az_gozlem: int = 2  # daha az gözlenen vokseller haritada sayılmaz
    engel_alt: float = 0.10  # zeminden yükseklik, metre
    engel_ust: float = 1.80


class VokselHarita:
    def __init__(self, ayar: FuzyonAyar | None = None) -> None:
        self.ayar = ayar or FuzyonAyar()
        self.anahtarlar = np.zeros(0, np.int64)  # sıralı
        self.sayilar = np.zeros(0, np.int64)

    def __len__(self) -> int:
        return len(self.anahtarlar)

    def noktalar(self, derinlik_m: np.ndarray, ic: IcParametreler, poz: np.ndarray) -> np.ndarray:
        """Seyreltilmiş pikselleri (N, 3) dünya noktalarına çevirir."""
        a = self.ayar
        v, u = np.mgrid[0:derinlik_m.shape[0]:a.adim_px, 0:derinlik_m.shape[1]:a.adim_px]
        z = derinlik_m[v, u]
        gecerli = (z > a.en_az_derinlik) & (z < a.en_fazla_derinlik)
        z, u, v = z[gecerli], u[gecerli], v[gecerli]
        kamera = np.stack([(u - ic.cx) * z / ic.fx, (v - ic.cy) * z / ic.fy, z], 1)
        return kamera @ poz[:3, :3].T + poz[:3, 3]

    def isle(self, derinlik_m: np.ndarray, ic: IcParametreler, poz: np.ndarray) -> int:
        """Bir kareyi haritaya işler; işlenen nokta sayısını döndürür."""
        dunya = self.noktalar(derinlik_m, ic, poz)
        if len(dunya) == 0:
            return 0
        yeni, sayi = np.unique(_paketle(np.floor(dunya / self.ayar.voksel)), return_counts=True)
        tum = np.concatenate([self.anahtarlar, yeni])
        self.anahtarlar, yer = np.unique(tum, return_inverse=True)
        toplam = np.zeros(len(self.anahtarlar), np.int64)
        np.add.at(toplam, yer, np.concatenate([self.sayilar, sayi]))
        self.sayilar = toplam
        return len(dunya)

    def vokseller(self) -> np.ndarray:
        """Yeterince gözlenen voksellerin merkezleri (N, 3), metre."""
        return (_ac(self.anahtarlar[self.sayilar >= self.ayar.en_az_gozlem]) + 0.5) * self.ayar.voksel

    def zemin_yuksekligi(self, merkez: np.ndarray) -> float:
        """Kameranın altındaki (y > 0) en kalabalık voksel katmanının y değeri."""
        alt = merkez[merkez[:, 1] > 0, 1]
        if len(alt) == 0:
            return float(merkez[:, 1].max())
        katman, sayi = np.unique(np.floor(alt / self.ayar.voksel).astype(np.int64), return_counts=True)
        return float((katman[np.argmax(sayi)] + 0.5) * self.ayar.voksel)

    def occupancy_grid(self) -> tuple[np.ndarray, dict]:
        """2B grid (uint8, satır = z, sütun = x) ve meta bilgisi (orijin, çözünürlük)."""
        a = self.ayar
        merkez = self.vokseller()
        if len(merkez) == 0:
            return np.full((1, 1), BILINMEYEN, np.uint8), {"cozunurluk_m": a.voksel, "orijin_xz_m": [0.0, 0.0]}
        zemin_y = self.zemin_yuksekligi(merkez)
        yukseklik = zemin_y - merkez[:, 1]  # y aşağı baktığı için
        zemin = np.abs(yukseklik) < a.engel_alt
        engel = (yukseklik >= a.engel_alt) & (yukseklik <= a.engel_ust)

        ij = np.floor(merkez[:, [0, 2]] / a.voksel).astype(np.int64)
        en_kucuk = ij.min(0)
        ij -= en_kucuk
        boyut = ij.max(0) + 1
        grid = np.full((boyut[1], boyut[0]), BILINMEYEN, np.uint8)
        grid[ij[zemin, 1], ij[zemin, 0]] = BOS
        grid[ij[engel, 1], ij[engel, 0]] = DOLU  # dolu, boşu ezer
        meta = {
            "cozunurluk_m": a.voksel,
            "orijin_xz_m": [float(en_kucuk[0] * a.voksel), float(en_kucuk[1] * a.voksel)],
            "zemin_y_m": zemin_y,
            "eksenler": "sütun = dünya x, satır = dünya z (ilk kamera çerçevesi)",
            "degerler": {"bos": BOS, "dolu": DOLU, "bilinmeyen": BILINMEYEN},
        }
        return grid, meta

    def kaydet(self, dizin: Path, ad: str = "harita") -> None:
        """occupancy PNG + meta JSON + yüksekliğe göre renklendirilmiş voksel PLY yazar."""
        dizin.mkdir(parents=True, exist_ok=True)
        grid, meta = self.occupancy_grid()
        cv2.imwrite(str(dizin / f"{ad}_occupancy.png"), grid)
        (dizin / f"{ad}_occupancy.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        merkez = self.vokseller()
        if len(merkez):
            ton = np.clip((meta["zemin_y_m"] - merkez[:, 1]) / 2.5, 0, 1)
            bgr = cv2.applyColorMap((ton * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0]
            renk = bgr[:, ::-1]
        else:
            renk = np.zeros((0, 3), np.uint8)
        ply_yaz(dizin / f"{ad}_vokseller.ply", merkez, renk)


def ply_yaz(yol: Path, noktalar: np.ndarray, renkler: np.ndarray) -> None:
    """İkili (little-endian) PLY nokta bulutu yazar."""
    tip = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    veri = np.empty(len(noktalar), tip)
    veri["x"], veri["y"], veri["z"] = noktalar[:, 0], noktalar[:, 1], noktalar[:, 2]
    veri["r"], veri["g"], veri["b"] = renkler[:, 0], renkler[:, 1], renkler[:, 2]
    baslik = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(veri)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(yol, "wb") as dosya:
        dosya.write(baslik.encode("ascii"))
        dosya.write(veri.tobytes())
