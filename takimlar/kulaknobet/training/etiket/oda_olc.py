"""Measurement on the 20 Dec room session (arka-oda, three devices, everything drone OFF): per device and per block
(segments.json, DJI clock) the window false-positive rate at the run's t_on and, with the deployed alarm rule
(src/yumusatma.py + the run's esik.json, 0.25 s hop), the fraction of time in alarm and alarms per hour.
FP32 ONNX on CPU.  usage: python oda_olc.py <run_dir> [<run_dir> ...] [--json out.json]
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

KOK = Path(__import__("os").environ.get("KN_STAGING", "."))   # working folder with _colab_geri/ and _data/ (not in the repo)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ozellik as oz  # noqa: E402
from yumusatma import alarm_bolumleri, esik_yukle  # noqa: E402
from oda20 import CIHAZ, OFFSET  # noqa: E402

AN = KOK / "_data" / "kayit_2012" / "oda" / "analiz"
SEG = json.loads((KOK / "_data" / "kayit_2012" / "oda" / "segments.json").read_text())["segments"]
HOP = 0.25


def olasilik(s, norm, x):
    h = int(HOP * oz.SR)
    n = 1 + (len(x) - oz.PENCERE) // h
    p = np.empty(n, np.float32)
    nm = s.get_inputs()[0].name
    for i in range(n):
        lg = s.run(None, {nm: oz.ozellik(x[i * h:i * h + oz.PENCERE], norm)})[0].reshape(-1)
        p[i] = 1.0 / (1.0 + np.exp(lg[0] - lg[1]))
    return p


def main():
    av = sys.argv[1:]
    jout = None
    if "--json" in av:
        i = av.index("--json")
        jout = Path(av[i + 1])
        av = av[:i] + av[i + 2:]
    args = av
    sonuc = {}
    X = {d: oz.wav_oku(AN / f"oda_{d}_16k.wav")[0] for d in CIHAZ}
    for run in map(Path, args):
        ayar = esik_yukle(run / "esik.json")
        norm = oz.normalizasyon_yukle(run / "normalizasyon.json")
        s = ort.InferenceSession(str(run / "model.onnx"), providers=["CPUExecutionProvider"])
        print(f"== {run.name}  t_on {ayar['t_on']:.3f} t_off {ayar['t_off']:.3f} k/n {ayar['k']}/{ayar['n']}")
        r = sonuc[run.name] = {}
        for t0, t1, kind, sp in SEG:
            if kind == "drop":
                continue
            for d in CIHAZ:
                a, b = t0 + OFFSET[d], t1 + OFFSET[d]
                a, b = max(a, 0.0), min(b, len(X[d]) / oz.SR)
                if b - a < 5:
                    continue
                x = X[d][int(a * oz.SR):int(b * oz.SR)]
                p = olasilik(s, norm, x)
                bol = alarm_bolumleri(p, HOP, oz.PENCERE / oz.SR, ayar)
                k = f"{kind}/{sp}/{d}"
                e = r.setdefault(k, {"sure_s": 0.0, "pencere": 0, "fp": 0, "alarm_s": 0.0, "alarm": 0})
                e["sure_s"] += len(x) / oz.SR
                e["pencere"] += len(p)
                e["fp"] += int((p >= ayar["t_on"]).sum())
                e["alarm_s"] += sum(q - o for o, q in bol)
                e["alarm"] += len(bol)
        for k in sorted(r):
            e = r[k]
            e["fpr"] = round(e["fp"] / max(e["pencere"], 1), 3)
            e["alarm_frac"] = round(e["alarm_s"] / e["sure_s"], 3)
            e["alarm_per_h"] = round(e["alarm"] / e["sure_s"] * 3600, 1)
            print(f"  {k:22s} {e['sure_s']/60:5.2f} min  window FPR {e['fpr']:6.1%}  in alarm {e['alarm_frac']:6.1%}  "
                  f"{e['alarm']:3d} alarms ({e['alarm_per_h']:.0f}/h)")
    if jout:
        jout.write_text(json.dumps(sonuc, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
