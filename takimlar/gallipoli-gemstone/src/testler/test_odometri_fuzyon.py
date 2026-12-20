"""Odometri ve füzyonun bilinen pozlu sentetik sahnede testleri."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.fuzyon import BILINMEYEN, BOS, DOLU, FuzyonAyar, VokselHarita, _ac, _paketle
from src.metrikler import ate
from src.odometri import Odometri, OdometriAyar
from src.testler.sahne import IC, poz, render
from src.veri import IcParametreler


def donme_hatasi_derece(R1: np.ndarray, R2: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1))))


def test_sahne_derinligi_dogru() -> None:
    _, derinlik, sinif = render(np.eye(4))
    assert derinlik[119, 160] == pytest.approx(3.0, abs=1e-3)  # karşı duvar z = 3
    assert sinif[-1, 160] == 0 and sinif[0, 160] == 1


def test_iki_kare_bilinen_goreli_poz() -> None:
    odo = Odometri(IC, OdometriAyar(olcek=1.0))
    gercek = poz(3.0, 0.05, 0.0, 0.10)
    for T in (np.eye(4), gercek):
        renk, derinlik, _ = render(T)
        sonuc = odo.isle(renk, derinlik)
    assert sonuc.basarili and sonuc.inlier > 50
    assert np.linalg.norm(sonuc.poz[:3, 3] - gercek[:3, 3]) < 0.01  # 1 cm
    assert donme_hatasi_derece(sonuc.poz[:3, :3], gercek[:3, :3]) < 0.5


def test_yorunge_ate_kucuk() -> None:
    odo = Odometri(IC, OdometriAyar(olcek=1.0))
    gercekler, tahminler = [], []
    for i in range(12):
        T = poz(1.5 * i, 0.03 * i, 0.0, 0.06 * i)
        renk, derinlik, _ = render(T)
        sonuc = odo.isle(renk, derinlik)
        assert sonuc.basarili
        gercekler.append(T[:3, 3])
        tahminler.append(sonuc.poz[:3, 3])
    assert ate(np.array(tahminler), np.array(gercekler)).rmse < 0.02


def test_dokusuz_karede_poz_korunur() -> None:
    odo = Odometri(IC, OdometriAyar(olcek=1.0))
    renk, derinlik, _ = render(np.eye(4))
    odo.isle(renk, derinlik)
    sonuc = odo.isle(np.zeros_like(renk), derinlik)
    assert not sonuc.basarili and odo.kayip_sayisi == 1
    np.testing.assert_array_equal(sonuc.poz, np.eye(4))


def test_kucultulmus_cozunurluk() -> None:
    ic2 = IcParametreler(600.0, 600.0, 319.5, 239.5, 640, 480)
    odo = Odometri(ic2, OdometriAyar(olcek=0.5))
    gercek = poz(2.0, 0.04, 0.0, 0.05)
    for T in (np.eye(4), gercek):
        renk, derinlik, _ = render(T, ic2)
        sonuc = odo.isle(renk, derinlik)
    assert np.linalg.norm(sonuc.poz[:3, 3] - gercek[:3, 3]) < 0.02


# --------------------------------------------------------------------------- füzyon


def test_anahtar_paketleme_gidis_donus() -> None:
    ijk = np.array([[0, 0, 0], [-5, 7, 123], [-1000, 999, -3]])
    np.testing.assert_array_equal(_ac(_paketle(ijk)), ijk)


def test_fuzyon_bilinen_pozla() -> None:
    harita = VokselHarita(FuzyonAyar(adim_px=2, en_fazla_derinlik=5.0))
    T = np.eye(4)
    _, derinlik, _ = render(T)
    harita.isle(derinlik, IC, T)
    n = len(harita)
    harita.isle(derinlik, IC, T)  # aynı kare: voksel sayısı değişmez, gözlemler artar
    assert len(harita) == n and n > 100
    grid, meta = harita.occupancy_grid()
    assert meta["zemin_y_m"] == pytest.approx(1.0, abs=0.06)  # kamera zeminden 1 m yukarıda
    x0, z0 = meta["orijin_xz_m"]
    sutun = round((0.0 - x0) / 0.05)
    satir = lambda z: round((z - z0) / 0.05)
    assert (grid[satir(2.95) - 1:satir(3.05) + 1, sutun] == DOLU).any()  # karşı duvar z = 3
    assert grid[satir(2.6), sutun] == BOS
    assert set(np.unique(grid)) <= {BOS, DOLU, BILINMEYEN}


def test_fuzyon_iki_poz_ayni_duvar() -> None:
    harita = VokselHarita(FuzyonAyar(adim_px=2, en_az_gozlem=1))
    for T in (poz(0, 0, 0, 0), poz(20, 0.3, 0, 0.5)):
        _, derinlik, _ = render(T)
        harita.isle(derinlik, IC, T)
    _, meta = harita.occupancy_grid()
    assert meta["zemin_y_m"] == pytest.approx(1.0, abs=0.06)
    assert harita.vokseller()[:, 1].max() <= 1.06  # zeminin altında voksel yok


def test_bos_harita_ve_kaydet(tmp_path: Path) -> None:
    harita = VokselHarita()
    harita.kaydet(tmp_path, "bos")
    _, derinlik, _ = render(np.eye(4))
    for _ in range(2):
        harita.isle(derinlik, IC, np.eye(4))
    harita.kaydet(tmp_path)
    grid = cv2.imread(str(tmp_path / "harita_occupancy.png"), cv2.IMREAD_UNCHANGED)
    assert grid.ndim == 2 and grid.dtype == np.uint8
    ply = (tmp_path / "harita_vokseller.ply").read_bytes()
    n = len(harita.vokseller())
    assert f"element vertex {n}".encode() in ply and len(ply.split(b"end_header\n", 1)[1]) == n * 15
