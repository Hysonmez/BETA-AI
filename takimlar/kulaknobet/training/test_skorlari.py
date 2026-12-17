#!/usr/bin/env python3
"""Per-window test scores of a finished run, on EXACTLY the windows egit.py used for its test numbers
(egit.sabit_pencereler, <= 20 non-overlapping windows per clip), with the clip/group of every window. Scores do
not depend on the threshold, so any threshold (e.g. the hall-recalibrated one) can then be evaluated offline.

  # Colab (data zips unpacked to /content/data):
  python training/test_skorlari.py --egitim runs/full_02 \
      --manifest /content/data/dji_flip/manifest.csv /content/data/itu_aris/manifest.csv --cikti test_skorlar.csv
  # anywhere, NumPy only:
  python training/test_skorlari.py --tablo test_skorlar.csv --esik 0.6590 0.7 0.8   [--kaynak dji_flip]

The --tablo step must reproduce egit's own test_kaynak_fpr at the run's t_on (full_02: DJI bg fp 31/200) before
any other threshold is trusted. FP32 ONNX (egit's numbers are PyTorch; |onnx - torch| ~ 7e-7).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI.parent / "src"))
sys.path.insert(0, str(BURASI))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    return (max(0.0, c - m), min(1.0, c + m))


def skorla(a) -> int:
    import onnxruntime as ort
    import ozellik
    from egit import manifestleri_yukle, sabit_pencereler   # needs torch (Colab); same code as the training run
    from metrikler import softmax
    klipler = [k for k in manifestleri_yukle(a.manifest, print) if k.split == "test"]
    ort_, std = ozellik.normalizasyon_yukle(a.egitim / "normalizasyon.json")
    sess = ort.InferenceSession(str(a.egitim / "model.onnx"), providers=["CPUExecutionProvider"])
    ad = sess.get_inputs()[0].name
    n = 0
    with open(a.cikti, "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["kaynak", "grup", "dosya", "pencere", "etiket", "p_drone"])
        for k in klipler:
            X, y, _ = sabit_pencereler([k])
            for i, (x, e) in enumerate(zip(X, y)):
                g = ozellik.normalize(ozellik.log_mel(x), ort_, std)[None, None].astype(np.float32)
                p = float(softmax(sess.run(None, {ad: g})[0])[0, 1])
                wr.writerow([k.kaynak, k.grup, Path(k.dosya).name, i, e, f"{p:.6f}"])
                n += 1
    print(f"[test_skorlari] {n} windows from {len(klipler)} test clips -> {a.cikti}")
    return 0


def tablo(a) -> int:
    rows = list(csv.DictReader(open(a.tablo, encoding="utf-8", newline="")))
    if a.kaynak:
        rows = [r for r in rows if r["kaynak"] in a.kaynak]
    kay = defaultdict(list)
    for r in rows:
        kay[r["kaynak"]].append(r)
    cikti = {}
    for t in a.esik:
        print(f"== t_on {t:.4f}")
        cikti[t] = {}
        for s, rr in sorted(kay.items()):
            neg = [float(r["p_drone"]) >= t for r in rr if r["etiket"] == "0"]
            pos = [float(r["p_drone"]) >= t for r in rr if r["etiket"] == "1"]
            fp, tp = sum(neg), sum(pos)
            lo, hi = wilson(fp, len(neg))
            rec = tp / len(pos) if pos else float("nan")
            print(f"  {s:10s} background FPR {fp}/{len(neg)} = {100 * fp / max(1, len(neg)):.1f} % "
                  f"[{100 * lo:.1f}-{100 * hi:.1f}]   drone recall {tp}/{len(pos)} = {100 * rec:.1f} %")
            per = defaultdict(lambda: [0, 0])
            for r in rr:
                if r["etiket"] == "0":
                    per[r["grup"]][0] += float(r["p_drone"]) >= t
                    per[r["grup"]][1] += 1
            if a.kayit_basina:
                for g, (k, n) in sorted(per.items()):
                    print(f"      {g:40s} {k}/{n}")
            cikti[t][s] = {"fp": fp, "n_neg": len(neg), "fpr_ci95": [lo, hi], "tp": tp, "n_pos": len(pos),
                           "kayit_basina_fp": {g: v for g, v in per.items()}}
    if a.rapor:
        a.rapor.write_text(json.dumps(cikti, indent=1) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--egitim", type=Path, help="run folder (model.onnx, normalizasyon.json)")
    ap.add_argument("--manifest", type=Path, nargs="+")
    ap.add_argument("--cikti", type=Path)
    ap.add_argument("--tablo", type=Path, help="score CSV from a previous run -> metrics per threshold")
    ap.add_argument("--esik", type=float, nargs="+", default=[])
    ap.add_argument("--kaynak", nargs="*")
    ap.add_argument("--kayit-basina", action="store_true", help="false positives per recording group")
    ap.add_argument("--rapor", type=Path)
    a = ap.parse_args()
    if a.tablo:
        return tablo(a)
    if not (a.egitim and a.manifest and a.cikti):
        ap.error("scoring needs --egitim, --manifest and --cikti")
    return skorla(a)


if __name__ == "__main__":
    sys.exit(main())
