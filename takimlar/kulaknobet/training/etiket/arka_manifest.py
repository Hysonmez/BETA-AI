"""Stage 3: drone-OFF background recordings (both devices, several places) -> own-mic negative clips + manifest.

Input files `arka-<place>-<device>.<ext>` (device = dji / iphone; place = sokak, park, ev, koridor, ...). Per file:
analiz.py makes the 16 kHz copy (project resampler) + inventory; the comb cue is printed so a forgotten drone would
be noticed (expected: no steady comb); speech (Silero VAD, +-1 s) and the first/last 5 s (sync clap, handling) are
dropped; the rest is cut into <= 30 s clips. Source = arka_<device> (own-mic, background only; device = dji, iphone,
usbc, ...). Split by PLACE: --test places are TEST ONLY (never training, never threshold), --val places are
validation only (threshold + model selection), the others training. Without --val every 4th 30 s time slot of the
training places goes to validation (same slot for every device). Nothing here ever touches test-seti/.

usage: python arka_manifest.py <dir with the recordings> <out_dir> --test park [--val koridor]
"""
import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

KOK = Path(__import__("os").environ.get("KN_STAGING", "."))   # working folder with _colab_geri/ and _data/ (not in the repo)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ozellik as oz  # noqa: E402
from etiketle import konusma  # noqa: E402

KENAR_S, KONUSMA_PAY_S, KLIP_S, MIN_S = 5.0, 1.0, 30.0, 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("girdi", type=Path)
    ap.add_argument("cikti", type=Path)
    ap.add_argument("--val", nargs="*", default=[], help="place(s) held out for validation")
    ap.add_argument("--test", nargs="+", required=True, help="place(s) held out for TEST ONLY")
    a = ap.parse_args()
    an = a.cikti / "analiz"
    an.mkdir(parents=True, exist_ok=True)
    (a.cikti / "audio").mkdir(exist_ok=True)
    rows, ozet = [], []
    for f in sorted(a.girdi.iterdir()):
        m = re.fullmatch(r"arka-([a-z0-9]+)-([a-z0-9]+)\.[a-z0-9]+", f.name.lower())
        if not m:
            continue
        yer, cihaz = m.group(1), m.group(2)
        ad = f"arka_{yer}_{cihaz}"
        subprocess.run([sys.executable, str(Path(__file__).with_name("analiz.py")), str(f), ad, str(an)], check=True)
        x, sr = oz.wav_oku(an / f"{ad}_16k.wav")
        n = len(x) / sr
        iyi = np.ones(int(n * 10), bool)                       # 0.1 s grid
        iyi[:int(KENAR_S * 10)] = False
        iyi[len(iyi) - int(KENAR_S * 10):] = False
        ks = konusma(an / f"{ad}_16k.wav")
        for b, e in ks:
            iyi[max(0, int((b - KONUSMA_PAY_S) * 10)):int((e + KONUSMA_PAY_S) * 10) + 1] = False
        split = "test" if yer in a.test else ("val" if yer in a.val else "train")
        sure, i, k = 0.0, 0, 0
        while i < len(iyi):
            if not iyi[i]:
                i += 1
                continue
            j = i
            sinir = (i // int(KLIP_S * 10) + 1) * int(KLIP_S * 10)      # fixed 30 s slots on the file clock
            while j < len(iyi) and iyi[j] and j < sinir:
                j += 1
            sp = split
            if split == "train" and not a.val and (i // int(KLIP_S * 10)) % 4 == 2:
                sp = "val"
            if (j - i) / 10 >= MIN_S:
                rel = f"audio/{ad}_{k:03d}.wav"
                oz.wav_yaz(a.cikti / rel, x[int(i / 10 * sr):int(j / 10 * sr)], sr)
                rows.append([rel, "arka_plan", sp, f"arka_{yer}_s{i // int(KLIP_S * 10):03d}", f"arka_{cihaz}", "own recording (MIT)",
                             round((j - i) / 10, 2), yer])
                sure += (j - i) / 10
                k += 1
            i = j
        npz = np.load(an / f"{ad}.npz")
        ozet.append({"dosya": f.name, "yer": yer, "cihaz": cihaz, "split": split, "sure_s": round(n, 1),
                     "kullanilan_s": round(sure, 1), "konusma_s": round(sum(e - b for b, e in ks), 1), "klip": k,
                     "comb_medyan": round(float(np.median(npz["comb"])), 2), "comb_p95": round(float(np.percentile(npz["comb"], 95)), 2)})
        print(ozet[-1])
    with open(a.cikti / "manifest.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["file", "label", "split", "group", "source", "licence", "duration_s", "place"])
        w.writerows(rows)
    (a.cikti / "ozet.json").write_text(json.dumps(ozet, indent=1) + "\n", encoding="utf-8")
    for s in ("train", "val", "test"):
        print(s, {c: round(sum(r[6] for r in rows if r[2] == s and r[4] == c) / 60, 1) for c in sorted({r[4] for r in rows})}, "min")


if __name__ == "__main__":
    main()
