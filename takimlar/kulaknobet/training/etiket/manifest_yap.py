"""Labels (reference clock) -> 16 kHz clips + manifest.csv for egit.py / test_seti_olustur.py.

labels.json:
{"sessions": {"icsalon-1": {"place": "icsalon",
                             "files": {"dji": {"name": "dji_16_153450", "offset_s": 0.0},
                                       "iphone": {"name": "icsalon_iphone_1", "offset_s": 12.34}},
                             "bands": [[t0, t1, "drone" | "arka"], ...],          # reference (DJI) clock
                             "drop": [[t0, t1, "reason"], ...]}}}                  # speech, disagreement, handling
device time = reference time + offset_s. Rules (user, 19 Dec): drop +-GUARD s around every band edge and every drop
interval; time blocks of BLOK s in the reference clock are shared by both devices (same group, same split).
icsalon -> train/val by block (every VAL_MOD-th block -> val); acikhava -> test only. Source = <place>_<device>.

20 Dec: optional per-session "test_after_s": T (reference clock) -> everything after T is TEST ONLY for every device
(held-out tail of the flight; +-GUARD around T is dropped), whatever the place.

usage: python manifest_yap.py labels.json <analiz_dir> <out_dir>
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

KOK = Path(__import__("os").environ.get("KN_STAGING", "."))   # working folder with _colab_geri/ and _data/ (not in the repo)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import ozellik as oz  # noqa: E402

GUARD, BLOK, VAL_MOD, VAL_KALAN, MIN_S = 3.0, 60.0, 5, 2, 1.0
ETIKET = {"drone": "drone", "arka": "arka_plan"}


def cikar(araliklar, kes):
    """intervals minus cut intervals."""
    out = []
    for a, b in araliklar:
        parca = [(a, b)]
        for c, d in kes:
            yeni = []
            for x, y in parca:
                if d <= x or c >= y:
                    yeni.append((x, y))
                else:
                    if c > x:
                        yeni.append((x, c))
                    if d < y:
                        yeni.append((d, y))
            parca = yeni
        out += parca
    return out


def main():
    lab = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    analiz, out = Path(sys.argv[2]), Path(sys.argv[3])
    (out / "audio").mkdir(parents=True, exist_ok=True)
    rows, ozet, uzak = [], defaultdict(float), []
    for ses_ad, s in lab["sessions"].items():
        place = s["place"]
        drop = [(a - GUARD, b + GUARD) for a, b, *_ in s.get("drop", [])]
        test_sonra = s.get("test_after_s")
        if test_sonra is not None:
            drop.append((test_sonra - GUARD, test_sonra + GUARD))
        for a, b, k in s["bands"]:
            ozet[(place, "labelled_" + k)] += b - a
        for dev, fi in s["files"].items():
            x, sr = oz.wav_oku(analiz / f"{fi['name']}_16k.wav")
            off = float(fi.get("offset_s", 0.0))
            src = f"{place}_{dev}"
            drop_d = drop + [(a - GUARD, b + GUARD) for a, b, *_ in s.get("drop_dev", {}).get(dev, [])]
            # far-range / uncertain slice (report only, never headline): no guard shrink, separate manifest
            for a, b, *_ in s.get("far_bands", []):
                i0, i1 = int(round((a + off) * sr)), int(round((b + off) * sr))
                if i0 >= 0 and i1 <= len(x):
                    rel = f"audio/{src}_far/{ses_ad}_far_{int(a * 10):06d}.wav"
                    (out / rel).parent.mkdir(parents=True, exist_ok=True)
                    oz.wav_yaz(out / rel, x[i0:i1], sr)
                    uzak.append({"file": rel, "label": "drone", "split": "test", "group": f"{ses_ad}_far",
                                 "source": f"{src}_far", "licence": "own recording (MIT)",
                                 "duration_s": round(b - a, 2), "session": ses_ad, "ref_start_s": a, "ref_end_s": b})
            for a, b, k in s["bands"]:
                parcalar = cikar([(a + GUARD, b - GUARD)], drop_d)
                for p0, p1 in parcalar:
                    t = np.floor(p0 / BLOK) * BLOK
                    while t < p1:
                        c0, c1 = max(p0, t), min(p1, t + BLOK)
                        blk = int(t // BLOK)
                        t += BLOK
                        if c1 - c0 < MIN_S:
                            continue
                        i0, i1 = int(round((c0 + off) * sr)), int(round((c1 + off) * sr))
                        if i0 < 0 or i1 > len(x):
                            continue
                        split = "test" if place == "acikhava" or (test_sonra is not None and c0 >= test_sonra) \
                            else ("val" if blk % VAL_MOD == VAL_KALAN else "train")
                        grup = f"{ses_ad}_b{blk:03d}"
                        rel = f"audio/{src}/{grup}_{ETIKET[k]}_{int(c0 * 10):06d}.wav"
                        (out / rel).parent.mkdir(parents=True, exist_ok=True)
                        oz.wav_yaz(out / rel, x[i0:i1], sr)
                        rows.append({"file": rel, "label": ETIKET[k], "split": split, "group": grup, "source": src,
                                     "licence": "own recording (MIT)", "duration_s": round(c1 - c0, 2),
                                     "session": ses_ad, "ref_start_s": round(c0, 2), "ref_end_s": round(c1, 2)})
                        ozet[(src, f"{split}_{ETIKET[k]}")] += c1 - c0
    with open(out / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if uzak:
        with open(out / "manifest_uzak.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(uzak[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(uzak)
    sayim = defaultdict(float)
    for r in rows:
        sayim[(r["source"], r["split"], r["label"])] += r["duration_s"]
    for k, v in sorted(sayim.items()):
        print(k, f"{v / 60:.1f} min")
    print({k: round(v / 60, 1) for k, v in sorted(ozet.items())})


if __name__ == "__main__":
    main()
