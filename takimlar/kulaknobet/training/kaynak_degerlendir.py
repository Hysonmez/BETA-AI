#!/usr/bin/env python3
"""Per-source evaluation of a trained run (FP32 ONNX on CPU): the "zero-shot" number = stage-1 model (public data
only) on OUR mic's sessions; compare with the stage-2 model on the same windows.

  python training/kaynak_degerlendir.py --egitim runs/full_01 --manifest ~/t3/data/own/manifest.csv \
      [--split test] [--kaynak hall_b own_bg] --rapor runs/full_01/sifir_atis.json

Windows: non-overlapping 0.96 s windows, at most --en-fazla per clip (default 40). The threshold is the run's own
esik.json (fixed on its validation set; never tuned here). Metrics per source and pooled.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI.parent / "src"))
import ozellik  # noqa: E402
from metrikler import ozet_metrikler, softmax  # noqa: E402


def pencereler(manifest: Path, split: str | None, kaynaklar: set | None, en_fazla: int):
    kok = manifest.parent
    for r in csv.DictReader(open(manifest, encoding="utf-8", newline="")):
        if split and r["split"] != split or kaynaklar and r.get("source") not in kaynaklar:
            continue
        x, sr = ozellik.wav_oku(kok / r["file"])
        x = ozellik.yeniden_ornekle(x, sr) if sr != ozellik.SR else x
        n = min(len(x) // ozellik.PENCERE, en_fazla)
        for i in range(n):
            yield r, x[i * ozellik.PENCERE:(i + 1) * ozellik.PENCERE]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--egitim", type=Path, required=True, help="run folder with model.onnx, normalizasyon.json, esik.json")
    ap.add_argument("--manifest", type=Path, nargs="+", required=True)
    ap.add_argument("--split", default="test", help="'' = all splits")
    ap.add_argument("--kaynak", nargs="*", help="only these sources (default all)")
    ap.add_argument("--en-fazla", type=int, default=40)
    ap.add_argument("--rapor", type=Path, required=True)
    a = ap.parse_args()

    import onnxruntime as ort
    sess = ort.InferenceSession(str(a.egitim / "model.onnx"), providers=["CPUExecutionProvider"])
    ad = sess.get_inputs()[0].name
    norm = ozellik.normalizasyon_yukle(a.egitim / "normalizasyon.json")
    esik_j = json.loads((a.egitim / "esik.json").read_text(encoding="utf-8"))
    esik = float(esik_j["esik"])
    y, p, kay = [], [], []
    for m in a.manifest:
        for r, x in pencereler(m, a.split or None, set(a.kaynak) if a.kaynak else None, a.en_fazla):
            L = sess.run(None, {ad: ozellik.ozellik(x, norm)})[0]
            p.append(float(softmax(L)[0, 1]))
            y.append(int(r["label"] == "drone"))
            kay.append(r.get("source", ""))
    if not y:
        raise SystemExit("no windows selected")
    y, p, kay = np.array(y), np.array(p), np.array(kay)
    rapor = {"egitim": str(a.egitim), "model_kimligi": esik_j.get("model_kimligi", ""), "esik": esik,
             "split": a.split, "pencere": int(len(y)), "hepsi": ozet_metrikler(y, p, esik), "kaynak": {}}
    for s in sorted(set(kay)):
        i = kay == s
        rapor["kaynak"][s] = {"pencere": int(i.sum()), "drone": int(y[i].sum()), **ozet_metrikler(y[i], p[i], esik)}
    a.rapor.parent.mkdir(parents=True, exist_ok=True)
    a.rapor.write_text(json.dumps(rapor, indent=1) + "\n", encoding="utf-8")
    h = rapor["hepsi"]
    print(f"[kaynak] {rapor['model_kimligi']} on {len(y)} windows ({int(y.sum())} drone): F1 {h['f1']:.4f}, "
          f"recall {h['duyarlilik']:.4f}, FPR {h['yanlis_pozitif_orani']:.4f}")
    for s, v in rapor["kaynak"].items():
        print(f"  {s:13s} n={v['pencere']:5d} drone={v['drone']:5d}  F1 {v['f1']:.4f}  recall {v['duyarlilik']:.4f}  "
              f"FPR {v['yanlis_pozitif_orani']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
