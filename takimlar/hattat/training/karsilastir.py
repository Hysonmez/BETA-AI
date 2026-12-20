"""TIDL (C7x öykünmesi) ile CPU (float ONNX) çıktılarını aynı karelerde karşılaştırır.

Kullanım: python3 karsilastir.py <model_klasoru> <goruntu_klasoru> [--adet 6] [--karo]
Her karede: CPU ve TIDL tespit sayısı (skor>=0.3) ve en iyi eşleşmelerin IoU ortalaması.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

BURASI = Path(__file__).resolve().parent
for aday in (BURASI.parent / "src", BURASI.parent / "hattat" / "src"):
    if (aday / "cikarim.py").exists():
        sys.path.insert(0, str(aday))
        break
from cikarim import KARO_H, KARO_W, Model, goruntu_oku  # noqa: E402


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    k = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return k / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k + 1e-9)


ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("goruntuler")
ap.add_argument("--adet", type=int, default=6)
ap.add_argument("--karo", action="store_true")
ap.add_argument("--esik", type=float, default=0.3)
a = ap.parse_args()

cpu = Model(Path(a.model), cpu_zorla=True)
tidl = Model(Path(a.model))
print("TIDL etkin:", tidl.tidl)
iou_listesi, fark = [], []
for yol in sorted(Path(a.goruntuler).glob("*.jpg"))[: a.adet]:
    img = goruntu_oku(yol)
    parca = img[:KARO_H, :KARO_W] if a.karo else img
    t, _ = cpu.girdi(parca)
    dc, _ = cpu.calistir(t)
    dt, _ = tidl.calistir(t)
    dc = dc[dc[:, 4] >= a.esik]
    dt = dt[dt[:, 4] >= a.esik]
    eslesme = [max((iou(c, d) for d in dt), default=0.0) for c in dc]
    skor_farki = [abs(c[4] - max(dt, key=lambda d: iou(c, d))[4]) for c in dc] if len(dt) else []
    iou_listesi += eslesme
    fark += skor_farki
    print(f"{yol.name[:45]:45s} CPU {len(dc):2d} | TIDL {len(dt):2d} | IoU ort {np.mean(eslesme) if eslesme else float('nan'):.3f}")
print(f"\nÖzet: eşleşme IoU ortalaması {np.mean(iou_listesi) if iou_listesi else float('nan'):.3f}, "
      f"skor farkı ortalaması {np.mean(fark) if fark else float('nan'):.3f}")
print(f"süre (ms): CPU {np.mean(cpu.sureler):.1f} | TIDL öykünme {np.mean(tidl.sureler):.1f}")
