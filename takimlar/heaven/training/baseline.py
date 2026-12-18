"""Klasik yöntem (karşılaştırma için): kirli piksel oranı ve renk istatistikleri + doğrusal regresyon.

Sinir ağı kullanmaz. Görüntüden elle tanımlanmış özellikler çıkarır (parlaklık ve
doygunluk istatistikleri, parlak/soluk piksel oranları) ve bunlarla güç kaybını
doğrusal olarak tahmin eder. Sinir ağının bu yöntemi ne kadar geçtiği README'de raporlanır.

Kullanım:
    python training/baseline.py --bolumler ../../../haven-veri/bolumler.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

KLASOR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KLASOR / "src"))
from onisleme import goruntu_oku  # noqa: E402


def ozellikler(goruntu: np.ndarray) -> np.ndarray:
    rgb = goruntu.astype(np.float32) / 255.0
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    parlaklik = mx
    doygunluk = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    return np.array([
        1.0,
        parlaklik.mean(), parlaklik.std(),
        doygunluk.mean(), doygunluk.std(),
        (parlaklik > 0.6).mean(),            # parlak (tozlu) piksel oranı
        ((doygunluk < 0.25) & (parlaklik > 0.35)).mean(),  # soluk, gri-kahve piksel oranı
        rgb[..., 0].mean() - rgb[..., 2].mean(),           # kırmızı-mavi farkı (toprak rengi)
    ], dtype=np.float64)


def matris(satirlar) -> tuple[np.ndarray, np.ndarray]:
    X = np.stack([ozellikler(goruntu_oku(r["yol"])) for r in satirlar])
    y = np.array([float(r["kayip_yuzde"]) for r in satirlar])
    return X, y


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bolumler", type=Path, required=True)
    p.add_argument("--test-seti", type=Path, default=KLASOR / "test-seti")
    p.add_argument("--egitim-ornek", type=int, default=6000)
    p.add_argument("--cikti", type=Path, default=None, help="sonuç JSON dosyası")
    args = p.parse_args()

    with open(args.bolumler, encoding="utf-8", newline="") as f:
        satirlar = list(csv.DictReader(f))
    egitim = [r for r in satirlar if r["bolum"] == "egitim"]
    val = [r for r in satirlar if r["bolum"] == "val"]
    rng = random.Random(0)
    egitim = rng.sample(egitim, min(args.egitim_ornek, len(egitim)))
    val = rng.sample(val, min(2000, len(val)))

    X, y = matris(egitim)
    w, *_ = np.linalg.lstsq(X, y, rcond=None)

    def mae(X_, y_):
        return float(np.abs(np.clip(X_ @ w, 0, 100) - y_).mean())

    sonuc = {"egitim_mae": mae(X, y), "val_mae": mae(*matris(val)) if val else None}

    with open(args.test_seti / "etiketler.csv", encoding="utf-8", newline="") as f:
        test = list(csv.DictReader(f))
    Xt = np.stack([ozellikler(goruntu_oku(args.test_seti / "ornekler" / r["dosya_adi"])) for r in test])
    yt = np.array([float(r["deger"]) for r in test])
    sonuc["test_mae"] = mae(Xt, yt)
    sonuc["test_mae_kayip_10_ustu"] = float(np.abs(np.clip(Xt @ w, 0, 100) - yt)[yt >= 10].mean()) \
        if (yt >= 10).any() else None

    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    if args.cikti:
        args.cikti.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
