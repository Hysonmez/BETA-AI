"""Testler için sentetik RGB-D oda sahnesi: bilinen pozdan ışın izlemeyle renk, derinlik ve sınıf.

Oda: x ∈ [-2, 2], y ∈ [-1.5, 1.0] (y aşağı; kamera zeminden 1 m yukarıda), z ∈ [-1, 3]. Her duvarın rastgele
blok dokusu vardır (ORB için köşe üretir). Renk, gerçek bir kamera gibi alias'sız olsun diye
2x süper örneklenip küçültülür. Sınıflar: zemin (0), diğer yüzeyler duvar_yapi (1).
"""

from __future__ import annotations

import cv2
import numpy as np

from src.veri import IcParametreler

IC = IcParametreler(fx=300.0, fy=300.0, cx=159.5, cy=119.5, genislik=320, yukseklik=240)
# (eksen, değer, sınıf): düzlem koordinat[eksen] = değer
DUZLEMLER = [(0, -2.0, 1), (0, 2.0, 1), (1, -1.5, 1), (1, 1.0, 0), (2, 3.0, 1), (2, -1.0, 1)]
_DOKU_HUCRE = 0.08  # metre


def _dokular(tohum: int = 7) -> list[np.ndarray]:
    rng = np.random.default_rng(tohum)
    return [cv2.GaussianBlur(rng.integers(30, 226, (128, 128), dtype=np.uint8), (3, 3), 0) for _ in DUZLEMLER]


_DOKU = _dokular()


def render(poz: np.ndarray, ic: IcParametreler = IC) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """T_dunya_kamera pozundan (BGR uint8, derinlik metre float32, sınıf uint8) üretir."""
    gri, _, _ = _isin_izle(poz, ic.olcekle(2.0))
    gri = cv2.resize(gri, (ic.genislik, ic.yukseklik), interpolation=cv2.INTER_AREA)
    _, derinlik, sinif = _isin_izle(poz, ic)
    return cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR), derinlik, sinif


def _isin_izle(poz: np.ndarray, ic: IcParametreler) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v, u = np.mgrid[0:ic.yukseklik, 0:ic.genislik].astype(np.float64)
    yon_kamera = np.stack([(u - ic.cx) / ic.fx, (v - ic.cy) / ic.fy, np.ones_like(u)], -1)  # z = 1
    R, t = poz[:3, :3], poz[:3, 3]
    yon = yon_kamera @ R.T
    en_iyi = np.full(u.shape, np.inf)
    gri = np.zeros(u.shape, np.uint8)
    sinif = np.zeros(u.shape, np.uint8)
    for i, (eksen, deger, s) in enumerate(DUZLEMLER):  # 6 düzlem; her biri vektörize
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = (deger - t[eksen]) / yon[..., eksen]
        lam = np.where(lam > 1e-6, lam, np.inf)
        daha_yakin = lam < en_iyi
        nokta = t + yon * np.where(np.isfinite(lam), lam, 0)[..., None]
        diger = [k for k in range(3) if k != eksen]
        a = np.floor(nokta[..., diger[0]] / _DOKU_HUCRE).astype(int) % 128
        b = np.floor(nokta[..., diger[1]] / _DOKU_HUCRE).astype(int) % 128
        gri = np.where(daha_yakin, _DOKU[i][a, b], gri)
        sinif = np.where(daha_yakin, s, sinif)
        en_iyi = np.where(daha_yakin, lam, en_iyi)
    derinlik = en_iyi.astype(np.float32)  # yon_kamera z = 1 olduğundan lam = z derinliği
    return gri, derinlik, sinif.astype(np.uint8)


def poz(yaw_derece: float, x: float, y: float, z: float) -> np.ndarray:
    a = np.deg2rad(yaw_derece)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    T[:3, 3] = [x, y, z]
    return T


def sentetik_kayit_yaz(kok, adet: int = 8, ic: IcParametreler | None = None, gt: bool = True):
    """src/kaydet.py biçiminde, bilinen yörüngeli sentetik bir sekans yazar (testler için)."""
    import json
    from pathlib import Path

    from src.geometri import tum_yaz

    ic = ic or IcParametreler(600.0, 600.0, 319.5, 239.5, 640, 480)  # D435i çözünürlüğü
    kok = Path(kok)
    (kok / "renk").mkdir(parents=True)
    (kok / "derinlik").mkdir()
    ad = kok.name
    satirlar, pozlar, zamanlar = ["kare,zaman,renk,derinlik"], [], []
    for i in range(adet):
        T = poz(1.0 * i, 0.02 * i, 0.0, 0.04 * i)
        renk, derinlik, _ = render(T, ic)
        dosya = f"{ad}_{i:06d}.png"
        cv2.imwrite(str(kok / "renk" / dosya), renk)
        cv2.imwrite(str(kok / "derinlik" / dosya), np.round(derinlik * 1000).astype(np.uint16))
        satirlar.append(f"{i},{i / 30:.6f},renk/{dosya},derinlik/{dosya}")
        pozlar.append(T)
        zamanlar.append(i / 30)
    (kok / "zaman.csv").write_text("\n".join(satirlar) + "\n")
    (kok / "kalibrasyon.json").write_text(json.dumps({
        "fx": ic.fx, "fy": ic.fy, "cx": ic.cx, "cy": ic.cy, "genislik": ic.genislik, "yukseklik": ic.yukseklik,
        "depth_scale": 0.001}))
    if gt:
        tum_yaz(kok / "gt.txt", np.array(zamanlar), np.array(pozlar))
    return kok
