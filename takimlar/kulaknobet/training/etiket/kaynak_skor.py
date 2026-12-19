"""Per-source window metrics of a model (FP32 ONNX on CPU) on test-seti/ornekler (info; the jury metric is INT8)."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import ozellik as oz
import onnxruntime as ort
run, ts = Path(sys.argv[1]), Path(sys.argv[2])
esik = json.loads((run / "esik.json").read_text())["t_on"]
norm = oz.normalizasyon_yukle(run / "normalizasyon.json")
s = ort.InferenceSession(str(run / "model.onnx"), providers=["CPUExecutionProvider"])
by = defaultdict(lambda: [0, 0, 0, 0])   # tp fp tn fn
for r in csv.DictReader(open(ts / "kaynaklar.csv", encoding="utf-8")):
    if r["sinif"] == "surekli":
        continue
    x, _ = oz.wav_oku(ts / r["dosya"])
    lg = s.run(None, {"giris": oz.ozellik(x, norm)})[0].reshape(-1)
    p = float(np.exp(lg[1]) / np.exp(lg).sum())
    y, yh = r["sinif"] == "drone", p >= esik
    for k in (r["kaynak"], "_ALL", "_ITU" if r["kaynak"] == "itu_aris" else None, "_OUTDOOR" if r["kaynak"].startswith("acikhava") else None):
        if k:
            by[k][0 if y and yh else 1 if yh else 2 if not y else 3] += 1
print(f"model {run.name} t_on {esik:.3f}")
for k, (tp, fp, tn, fn) in sorted(by.items()):
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    print(f"{k:18s} n={tp+fp+tn+fn:3d} F1={f1:.3f} recall={tp/max(tp+fn,1):.3f} FPR={fp/max(fp+tn,1):.3f} (tp{tp} fp{fp} tn{tn} fn{fn})")
