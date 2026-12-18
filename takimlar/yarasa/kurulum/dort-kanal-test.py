"""Dört kanallı kayıtta kanal sağlığını ve tık hizasını ölçer.

Mikrofonlar bağlandıktan sonra ilk kontrol: her kanalda sinyal var mı, aynı tık
dört kanalda kaç örnek kaymış, kanallar birbirine ne kadar benziyor? Beklenen
en büyük gecikme 180 mm kare dizide 0.742 ms ≈ 11.9 örnek (16 kHz).

    python3 kurulum/dort-kanal-test.py --dosya /tmp/tik.wav
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_KOK / "src"))

from okuyucu import oku_wav  # noqa: E402

SES_HIZI = 343.0
KENAR_M = 0.180


def zarf(x: np.ndarray, pencere: int = 32) -> np.ndarray:
    return np.convolve(np.abs(x), np.ones(pencere) / pencere, mode="same")


def ilk_gecis(x: np.ndarray, esik_db: float) -> int | None:
    z = zarf(x)
    tepe = float(np.max(z))
    if tepe <= 0:
        return None
    esik = tepe * 10.0 ** (esik_db / 20.0)
    indeks = np.flatnonzero(z >= esik)
    return int(indeks[0]) if indeks.size else None


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="dort kanal saglik ve tik hizasi")
    ayristirici.add_argument("--dosya", type=Path, required=True)
    ayristirici.add_argument("--kanal", type=int, default=4)
    ayristirici.add_argument("--esik-db", type=float, default=-30.0)
    ayarlar = ayristirici.parse_args()

    x, sr = oku_wav(ayarlar.dosya)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[1] < ayarlar.kanal:
        raise SystemExit(f"dosyada {x.shape[1]} kanal var, {ayarlar.kanal} bekleniyordu")
    x = x[:, :ayarlar.kanal]

    print(f"dosya: {ayarlar.dosya} · {sr} Hz · {x.shape[1]} kanal · "
          f"{x.shape[0] / sr:.1f} s")
    print(f"beklenen en buyuk gecikme: "
          f"{KENAR_M * np.sqrt(2) / SES_HIZI * 1000:.3f} ms = "
          f"{KENAR_M * np.sqrt(2) / SES_HIZI * sr:.1f} ornek")

    baslangiclar = []
    print("\nkanal   tepe dBFS   rms dBFS   ilk gecis   ch0'a gore")
    for i in range(x.shape[1]):
        kanal = x[:, i].astype(np.float64)
        tepe = 20 * np.log10(np.max(np.abs(kanal)) + 1e-12)
        rms = 20 * np.log10(np.sqrt(np.mean(kanal ** 2)) + 1e-12)
        basla = ilk_gecis(kanal, ayarlar.esik_db)
        baslangiclar.append(basla)
        fark = "" if basla is None or baslangiclar[0] is None else f"{basla - baslangiclar[0]:+d} ornek"
        print(f"{i:5d}   {tepe:8.1f}   {rms:8.1f}   "
              f"{'-' if basla is None else f'{basla}':>10s}   {fark}")

    korelasyon = np.corrcoef(x.T.astype(np.float64))
    print("\nkanal korelasyonu:")
    for satir in korelasyon:
        print("  " + " ".join(f"{v:+.2f}" for v in satir))

    sorunlar = []
    for i, basla in enumerate(baslangiclar):
        if basla is None:
            sorunlar.append(f"kanal {i}: tik bulunamadi")
        elif basla < 0:
            sorunlar.append(f"kanal {i}: negatif baslangic")
    if all(b is not None for b in baslangiclar):
        sapma = max(baslangiclar) - min(baslangiclar)
        beklenen = int(np.ceil(KENAR_M * np.sqrt(2) / SES_HIZI * sr))
        if sapma > beklenen + 2:
            sorunlar.append(f"kanallar arasi sapma {sapma} ornek; beklenen <= {beklenen}")
        print(f"\nkanallar arasi sapma: {sapma} ornek "
              f"({sapma / sr * 1000:.2f} ms)")

    if sorunlar:
        print("\nSORUN:")
        for s in sorunlar:
            print("  -", s)
        return 1
    print("\nOK: dort kanalda da tik var ve sapma geometriyle uyumlu.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
