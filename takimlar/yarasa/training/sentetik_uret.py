"""Yalnızca duman testi için sentetik klip üreticisi.

Bu klipler, değerlendirme hattı donanım ve veri seti olmadan çalıştırılabilsin diye
var. Projenin test seti DEĞİLDİR: teslim edilen `test-seti/` tek kanallı 54 held-out
kliptir (dört mikrofonlu dizi ve azimut yol haritasındadır).
"""

from __future__ import annotations

import argparse
import csv
import wave
from pathlib import Path

import numpy as np

SINIFLAR = ("drone", "helikopter", "ucak", "arka-plan")


def _normalize(x: np.ndarray, tepe: float = 0.6) -> np.ndarray:
    en_buyuk = float(np.max(np.abs(x))) or 1.0
    return (tepe * x / en_buyuk).astype(np.float32)


def _pembe(ornek: int, rng: np.random.Generator) -> np.ndarray:
    beyaz = rng.standard_normal(ornek)
    frekans = np.fft.rfft(beyaz)
    olcek = np.ones_like(frekans)
    olcek[1:] = 1.0 / np.sqrt(np.arange(1, frekans.size))
    return np.fft.irfft(frekans * olcek, n=ornek).astype(np.float32)


def drone(sr: int, sure: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(sr * sure)) / sr
    f0 = rng.uniform(110, 170)
    jitter = 1.0 + 0.01 * np.sin(2 * np.pi * 0.7 * t)
    x = np.zeros_like(t)
    for k in range(1, 9):
        x += (1.0 / k) * np.sin(2 * np.pi * k * f0 * np.cumsum(jitter) / sr)
    x += 0.05 * _pembe(t.size, rng)
    return _normalize(x)


def helikopter(sr: int, sure: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(sr * sure)) / sr
    thump = 0.6 * np.sin(2 * np.pi * rng.uniform(18, 25) * t)
    turbine = 0.5 * np.sin(2 * np.pi * rng.uniform(320, 620) * t)
    harmonik = 0.3 * np.sin(2 * np.pi * rng.uniform(900, 1400) * t)
    x = thump + turbine + harmonik + 0.08 * _pembe(t.size, rng)
    return _normalize(x)


def ucak(sr: int, sure: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(sr * sure)) / sr
    gurultu = _pembe(t.size, rng)
    zarfli = gurultu * (0.7 + 0.3 * np.sin(2 * np.pi * 0.3 * t))
    rumble = 0.4 * np.sin(2 * np.pi * rng.uniform(60, 120) * t)
    return _normalize(zarfli + rumble)


def arka_plan(sr: int, sure: float, rng: np.random.Generator) -> np.ndarray:
    x = _pembe(int(sr * sure), rng)
    return _normalize(x, tepe=0.15)


URETICILER = {
    "drone": drone,
    "helikopter": helikopter,
    "ucak": ucak,
    "arka-plan": arka_plan,
}


def wav_yaz(yol: Path, x: np.ndarray, sr: int) -> None:
    veri = np.clip(x, -1.0, 1.0)
    pcm = (veri * 32767.0).astype("<i2")
    with wave.open(str(yol), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="sahte klipler (yalnizca duman testi)")
    ayristirici.add_argument("--cikti", type=Path, required=True)
    ayristirici.add_argument("--ornek", type=int, default=8, help="sinif basina klip sayisi")
    ayristirici.add_argument("--sr", type=int, default=16000)
    ayristirici.add_argument("--sure", type=float, default=2.0)
    ayristirici.add_argument("--tohum", type=int, default=7)
    ayarlar = ayristirici.parse_args()

    ayarlar.cikti.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(ayarlar.tohum)
    satirlar = []
    for sinif in SINIFLAR:
        for i in range(ayarlar.ornek):
            ad = f"{sinif}_{i:03d}.wav"
            wav_yaz(ayarlar.cikti / ad, URETICILER[sinif](ayarlar.sr, ayarlar.sure, rng), ayarlar.sr)
            satirlar.append({"dosya_adi": ad, "sinif": sinif, "azimut": ""})

    with open(ayarlar.cikti / "etiketler.csv", "w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=("dosya_adi", "sinif", "azimut"))
        yazici.writeheader()
        yazici.writerows(satirlar)

    print(f"{len(satirlar)} klip yazildi: {ayarlar.cikti}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
