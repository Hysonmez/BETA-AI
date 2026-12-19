"""Measurement only (never a tuning input): run a model (FP32 ONNX, CPU) over the continuous OUTDOOR session at 0.25 s
hop with the deployed alarm hysteresis (src/yumusatma.py + the run's esik.json) and report
  - background part (user-confirmed drone OFF, ref 540-900 s): alarms per hour, fraction of time in alarm
  - flights (labelled drone bands): fraction of drone time in alarm, per flight detected or not
  - far-range slice (manifest_uzak.csv): window detections (report only)
usage: python akis_olcum.py <run_dir> [<run_dir> ...]"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

KOK = Path(__import__("os").environ.get("KN_STAGING", "."))   # working folder with _colab_geri/ and _data/ (not in the repo)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import ozellik as oz  # noqa: E402
from yumusatma import alarm_bolumleri, esik_yukle  # noqa: E402

A = KOK / "_data" / "kayit_1812"
L = json.loads((A / "labels.json").read_text())["sessions"]["acikhava"]
HOP = 0.25


def olasilik(s, norm, x):
    n = 1 + (len(x) - oz.PENCERE) // int(HOP * oz.SR)
    p = np.empty(n, np.float32)
    for i in range(n):
        w = x[i * int(HOP * oz.SR):i * int(HOP * oz.SR) + oz.PENCERE]
        lg = s.run(None, {"giris": oz.ozellik(w, norm)})[0].reshape(-1)
        p[i] = 1.0 / (1.0 + np.exp(lg[0] - lg[1]))
    return p


def ortusme(bol, a, b):
    return sum(max(0.0, min(e, b) - max(s_, a)) for s_, e in bol)


for run in map(Path, sys.argv[1:]):
    ayar = esik_yukle(run / "esik.json")
    norm = oz.normalizasyon_yukle(run / "normalizasyon.json")
    s = ort.InferenceSession(str(run / "model.onnx"), providers=["CPUExecutionProvider"])
    print(f"== {run.name}  t_on {ayar['t_on']:.3f} t_off {ayar['t_off']:.3f} k/n {ayar['k']}/{ayar['n']}")
    for dev, fi in L["files"].items():
        x, _ = oz.wav_oku(A / "analiz" / f"{fi['name']}_16k.wav")
        off = fi["offset_s"]
        # background: ref 540-900
        a0, a1 = 540 + off, 900 + off
        xb = x[int(a0 * oz.SR):int(a1 * oz.SR)]
        bol = alarm_bolumleri(olasilik(s, norm, xb), HOP, oz.PENCERE / oz.SR, ayar)
        sure = len(xb) / oz.SR
        alarm_s = sum(e - b for b, e in bol)
        print(f"  {dev:6s} background {sure/60:.1f} min: {len(bol)} alarms = {len(bol)/sure*3600:.0f}/h, "
              f"in alarm {alarm_s/sure:.0%} of the time")
        # flights: whole labelled span 258-510 replayed, fraction of each drone band in alarm
        f0, f1 = 250 + off, 520 + off
        xf = x[int(f0 * oz.SR):int(f1 * oz.SR)]
        bolf = [(b + 250, e + 250) for b, e in alarm_bolumleri(olasilik(s, norm, xf), HOP, oz.PENCERE / oz.SR, ayar)]
        parca = []
        for b0, b1, k in L["bands"]:
            if k != "drone" or (dev == "iphone" and b0 >= 366 and b1 <= 432):
                continue
            parca.append(f"{b0}-{b1}s {ortusme(bolf, b0, b1) / (b1 - b0):.0%}")
        print(f"  {dev:6s} flights (share of drone time in alarm): " + ", ".join(parca))
    uz = list(csv.DictReader(open(A / "own18" / "manifest_uzak.csv", encoding="utf-8")))
    for r in uz:
        x, _ = oz.wav_oku(A / "own18" / r["file"])
        w = oz.pencereler(x)
        p = [float(1 / (1 + np.exp(np.subtract(*s.run(None, {"giris": oz.ozellik(v, norm)})[0].reshape(-1))))) for v in w]
        print(f"  far-range slice {r['source']} ({r['ref_start_s']}-{r['ref_end_s']} s): "
              f"{sum(q >= ayar['t_on'] for q in p)}/{len(p)} windows >= t_on; p = {[round(q, 2) for q in p]}")
