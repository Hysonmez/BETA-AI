#!/usr/bin/env python3
"""Synthetic audio for tests and pipeline smoke runs ONLY (never for training a real model or test-seti/).

drone      = rotor-like harmonic series (blade-pass f0 150-400 Hz, slow FM) + coloured noise
arka_plan  = coloured noise, occasionally with a low engine-like hum
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import ozellik  # noqa: E402


def renkli_gurultu(rng, n, egim=-1.0):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.maximum(np.arange(X.shape[0]), 1.0)
    y = np.fft.irfft(X * f ** (egim / 2.0), n)
    return y / (np.std(y) + 1e-12)


def drone(rng, n, sr=ozellik.SR, snr_db=None):
    t = np.arange(n) / sr
    f0 = rng.uniform(150, 400)
    fm = 1.0 + 0.01 * np.sin(2 * np.pi * rng.uniform(0.2, 1.0) * t)
    faz = 2 * np.pi * f0 * np.cumsum(fm) / sr
    x = sum((1.0 / k) * np.sin(k * faz + rng.uniform(0, 6.28)) for k in range(1, 12))
    x = x / np.std(x)
    snr_db = rng.uniform(0, 15) if snr_db is None else snr_db
    y = x * 10 ** (snr_db / 20) + renkli_gurultu(rng, n, rng.uniform(-2, 0))
    return (0.1 * y / np.std(y)).astype(np.float32)


def arka_plan(rng, n, sr=ozellik.SR):
    y = renkli_gurultu(rng, n, rng.uniform(-2.5, 0))
    if rng.random() < 0.3:
        t = np.arange(n) / sr
        y = y + 0.5 * np.sin(2 * np.pi * rng.uniform(30, 90) * t)
    return (rng.uniform(0.01, 0.2) * y / np.std(y)).astype(np.float32)


def test_seti_yaz(kok: Path, n_pencere: int = 20, n_surekli: int = 2, tohum: int = 0) -> None:
    """Write a tiny test-seti/ in our documented layout."""
    rng = np.random.default_rng(tohum)
    (kok / "siniflar.txt").parent.mkdir(parents=True, exist_ok=True)
    (kok / "siniflar.txt").write_text("arka_plan\ndrone\n", encoding="utf-8")
    for i in range(n_pencere):
        ozellik.wav_yaz(kok / "ornekler" / "drone" / f"sentetik_d_{i:04d}.wav", drone(rng, ozellik.PENCERE))
        ozellik.wav_yaz(kok / "ornekler" / "arka_plan" / f"sentetik_a_{i:04d}.wav", arka_plan(rng, ozellik.PENCERE))
    satirlar = []
    for j in range(n_surekli):
        sure = 30.0
        n = int(sure * ozellik.SR)
        x = arka_plan(rng, n)
        bas, bit = 10.0, 18.0
        a, b = int(bas * ozellik.SR), int(bit * ozellik.SR)
        x[a:b] = x[a:b] + drone(rng, b - a, snr_db=10)
        ad = f"sentetik_s_{j:02d}.wav"
        ozellik.wav_yaz(kok / "surekli" / ad, x)
        satirlar.append([ad, bas, bit, "drone"])
    with open(kok / "surekli" / "etiketler.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dosya_adi", "baslangic_s", "bitis_s", "sinif"])
        w.writerows(satirlar)


def egitim_verisi_yaz(kok: Path, n_dosya: int = 40, tohum: int = 1) -> Path:
    """Write synthetic 'recordings' + manifest.csv in the training manifest format (smoke tests of egit.py)."""
    rng = np.random.default_rng(tohum)
    satirlar = []
    for i in range(n_dosya):
        split = "train" if i % 5 < 3 else ("val" if i % 5 == 3 else "test")
        for etiket, fn in (("drone", drone), ("arka_plan", arka_plan)):
            n = int(rng.uniform(1.5, 4.0) * ozellik.SR)
            rel = f"{split}/{etiket}/sent_{etiket}_{i:03d}.wav"
            ozellik.wav_yaz(kok / rel, fn(rng, n))
            satirlar.append([rel, etiket, split, f"sent_{etiket}_{i:03d}", "sentetik", "n/a"])
    yol = kok / "manifest.csv"
    with open(yol, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "label", "split", "group", "source", "licence"])
        w.writerows(satirlar)
    return yol


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", type=Path)
    ap.add_argument("--egitim", type=Path)
    a = ap.parse_args()
    if a.test_seti:
        test_seti_yaz(a.test_seti)
    if a.egitim:
        print(egitim_verisi_yaz(a.egitim))
