#!/usr/bin/env python3
"""test-seti/ klasörünü yazar: eğitimde hiç kullanılmayan uçuşlardan (ayrı tohum aralığı, 5000+)
sınıf başına eşit sayıda pencere.

    python test_seti_yaz.py --ucuslar ucus_test --cikti ../test-seti --adet 400
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ozellik import SUTUNLAR  # noqa: E402
from saldiri import SINIFLAR, veri_seti  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ucuslar", type=Path, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--adet", type=int, default=400)
    p.add_argument("--tohum", type=int, default=20261220)
    p.add_argument("--kart", type=Path, help="eğitimde kullanılmamış kart kaydı/kayıtları (*.npy)")
    a = p.parse_args()
    ucuslar = [np.load(f) for f in sorted(a.ucuslar.glob("*.npy"))]
    ucuslar = [u for u in ucuslar if len(u) > 200]
    kart = [np.load(f) for f in sorted(a.kart.glob("*.npy"))] if a.kart else []
    X, y = veri_seti(ucuslar, a.adet, a.tohum, kart, 0.3)
    ornekler = a.cikti / "ornekler"
    ornekler.mkdir(parents=True, exist_ok=True)
    (a.cikti / "siniflar.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")
    satirlar = ["dosya_adi,sinif"]
    for i, (x, s) in enumerate(zip(X, y), 1):
        ad = f"ornek_{i:03d}.csv"
        np.savetxt(ornekler / ad, x, delimiter=",", header=",".join(SUTUNLAR), comments="", fmt="%.5f")
        satirlar.append(f"{ad},{SINIFLAR[s]}")
    (a.cikti / "etiketler.csv").write_text("\n".join(satirlar) + "\n", encoding="utf-8")
    print(f"{len(X)} örnek yazıldı ({len(ucuslar)} uçuştan): {a.cikti}")


if __name__ == "__main__":
    main()
