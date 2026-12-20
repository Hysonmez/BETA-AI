#!/usr/bin/env python3
"""TIDL INT8 kalibrasyonu için eğitim bölümünden sınıflara dengeli dağılmış görüntüler seçer.

  python training/kalibrasyon_sec.py --goruntuler veri/train/images --etiketler veri/train/labels \
      --veri-yaml veri/data.yaml --cikti ../yerel/kalibrasyon --adet 40 --tohum 0

Kalibrasyon görüntüleri yalnızca derleme sırasında kullanılır, repoya eklenmez. Test bölümünden
görüntü SEÇMEYİN: kalibrasyon da modelin gördüğü veri sayılır.
"""
import argparse
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_seti_hazirla import UZANTILAR, etiket_oku, sinif_eslemesi  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goruntuler", required=True)
    ap.add_argument("--etiketler", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--veri-yaml", default=None)
    ap.add_argument("--adet", type=int, default=40)
    ap.add_argument("--tohum", type=int, default=0)
    a = ap.parse_args()

    esleme = sinif_eslemesi(a.veri_yaml) if a.veri_yaml else None
    sinif_gor = defaultdict(list)
    for g in sorted(p for p in Path(a.goruntuler).iterdir() if p.suffix.lower() in UZANTILAR):
        e = Path(a.etiketler) / (g.stem + ".txt")
        if e.exists():
            for c in {s[0] for s in etiket_oku(e, esleme)}:
                sinif_gor[c].append(g)

    random.seed(a.tohum)
    sira = {c: random.sample(v, len(v)) for c, v in sinif_gor.items()}
    secilen = []
    while len(secilen) < a.adet and any(sira.values()):
        for c in sorted(sira):
            while sira[c]:
                g = sira[c].pop()
                if g not in secilen:
                    secilen.append(g)
                    break
            if len(secilen) >= a.adet:
                break

    cikti = Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    for i, g in enumerate(secilen, 1):
        shutil.copy(g, cikti / f"kalibrasyon_{i:03d}{g.suffix.lower()}")
    print(f"{len(secilen)} görüntü -> {cikti}")


if __name__ == "__main__":
    main()
