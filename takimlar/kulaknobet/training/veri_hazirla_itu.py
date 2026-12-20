#!/usr/bin/env python3
"""Prepare the ITU ARIS Lab. Acoustic Drone Dataset (Zenodo 22682339, CC BY 4.0) for KulakNöbet.

The dataset ships 1.0 s segments at 22,050 Hz cut with 50 % overlap from 35 drone intervals and 20 background
blocks (groups.json). We
  1. rebuild one continuous stream per group (segment k's second half == segment k+1's first half is VERIFIED
     sample-exactly; where a chain breaks, a new stream starts, so no audio is ever duplicated),
  2. resample each stream 22,050 -> 16,000 Hz (src/ozellik.yeniden_ornekle == scipy.signal.resample_poly, tested),
  3. assign splits from split_interval_disjoint.json (per group; a group never spans two splits),
  4. write  audio/<split>/<label>/itu_<group>_<chain>.wav  +  manifest.csv  (file,label,split,group,source,licence,...)
     and pencereler.csv = non-overlapping 15,360-sample windows per stream (no padding; remainder dropped).

Labels: drone -> 'drone', background -> 'arka_plan'.
Usage:  python training/veri_hazirla_itu.py --giris <unzipped dataset root> --cikis ~/t3/data/itu_aris
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import ozellik  # noqa: E402

ETIKET = {"drone": "drone", "background": "arka_plan"}
KAYNAK = "itu_aris"
LISANS = "CC BY 4.0"


def int16_oku(yol: Path) -> tuple[np.ndarray, int]:
    x, sr = ozellik.wav_oku(yol)
    return np.round(x * 32768.0).astype(np.int32), sr     # exact integer samples for the overlap check


def zincirler(segmentler: list[np.ndarray]) -> tuple[list[np.ndarray], int]:
    """Stitch 50 %-overlapping segments; returns (streams, number of chain breaks)."""
    akislar, kirik = [], 0
    akim = segmentler[0].copy()
    for onceki, sonraki in zip(segmentler, segmentler[1:]):
        yarim = len(onceki) // 2
        if len(onceki) == len(sonraki) and np.array_equal(onceki[yarim:], sonraki[:len(onceki) - yarim]):
            akim = np.concatenate([akim, sonraki[len(onceki) - yarim:]])
        else:
            kirik += 1
            akislar.append(akim)
            akim = sonraki.copy()
    akislar.append(akim)
    return akislar, kirik


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--giris", type=Path, required=True, help="dataset root (contains groups.json, audio/, splits/)")
    ap.add_argument("--cikis", type=Path, required=True)
    ap.add_argument("--split-dosyasi", default="splits/split_interval_disjoint.json")
    args = ap.parse_args()

    kok, cikis = args.giris, args.cikis
    gruplar = json.loads((kok / "groups.json").read_text(encoding="utf-8"))
    atama = json.loads((kok / args.split_dosyasi).read_text(encoding="utf-8"))["assignment"]
    aralik = {f"drone_interval_{iv['group_id']:02d}": iv for iv in gruplar.get("intervals", [])}

    grup_seg = defaultdict(list)
    for s in gruplar["segments"]:
        grup_seg[s["group"]].append(s)

    manifest, pencereler, ozet = [], [], defaultdict(lambda: [0, 0, 0.0, 0])
    toplam_kirik = 0
    for grup in sorted(grup_seg):
        seg = sorted(grup_seg[grup], key=lambda s: int(re.search(r"(\d+)\.wav$", s["file"]).group(1)))
        splitler = {atama[s["file"]] for s in seg}
        if len(splitler) != 1:
            raise ValueError(f"group {grup} spans splits {splitler}")
        split = splitler.pop()
        etiket = ETIKET[seg[0]["label"]]
        sesler, sr0 = [], None
        for s in seg:
            x, sr = int16_oku(kok / s["file"])
            if sr0 is None:
                sr0 = sr
            if sr != sr0:
                raise ValueError(f"{s['file']}: sample rate {sr} != {sr0}")
            sesler.append(x)
        akislar, kirik = zincirler(sesler)
        toplam_kirik += kirik
        for z, akim in enumerate(akislar):
            y = ozellik.yeniden_ornekle(akim.astype(np.float64) / 32768.0, sr0, ozellik.SR)
            rel = f"audio/{split}/{etiket}/itu_{grup}_{z:02d}.wav"
            ozellik.wav_yaz(cikis / rel, y)
            sure = len(y) / ozellik.SR
            iv = aralik.get(grup, {})
            manifest.append({"file": rel, "label": etiket, "split": split, "group": f"itu_{grup}", "source": KAYNAK,
                             "licence": LISANS, "duration_s": round(sure, 3), "n_segments": len(seg),
                             "chain": z, "interval_start_s": iv.get("start_s", ""), "interval_end_s": iv.get("end_s", "")})
            n_w = len(y) // ozellik.PENCERE
            for k in range(n_w):
                pencereler.append({"file": rel, "start_sample": k * ozellik.PENCERE, "label": etiket,
                                   "split": split, "group": f"itu_{grup}"})
            o = ozet[(split, etiket)]
            o[0] += 1; o[1] += n_w; o[2] += sure; o[3] += kirik if z == 0 else 0

    cikis.mkdir(parents=True, exist_ok=True)
    for ad, satirlar in (("manifest.csv", manifest), ("pencereler.csv", pencereler)):
        with open(cikis / ad, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
            w.writeheader()
            w.writerows(satirlar)
    ust = cikis / "upstream"
    ust.mkdir(exist_ok=True)
    for ad in ("README.md", "LICENSE", "metadata.json", "groups.json", "splits/split_interval_disjoint.json",
               "splits/split_temporal.json", "SHA256SUMS"):
        if (kok / ad).is_file():
            shutil.copy2(kok / ad, ust / Path(ad).name)
    (cikis / "ATTRIBUTION.txt").write_text(
        "Muhacıroğlu, İ. M. and Akgül, T. (2026). ITU ARIS Lab. Acoustic Drone Dataset (v1.0.0). Zenodo. "
        "https://doi.org/10.5281/zenodo.22682339. Licence: CC BY 4.0. Changes: 50 %-overlapping 1 s segments "
        "re-stitched into continuous streams per source group, resampled 22,050 -> 16,000 Hz, "
        "split per split_interval_disjoint.json.\n", encoding="utf-8")

    print(f"{'split':6} {'label':10} {'streams':>7} {'windows':>8} {'minutes':>8} {'breaks':>6}")
    for (split, etiket), (n_a, n_w, sure, kir) in sorted(ozet.items()):
        print(f"{split:6} {etiket:10} {n_a:7d} {n_w:8d} {sure / 60:8.1f} {kir:6d}")
    print(f"chain breaks total: {toplam_kirik}. Expected: 0 for drone intervals (50 %-overlap segments stitch "
          f"sample-exactly); background segments in ITU ARIS v1.0.0 are separate non-contiguous 1 s snippets, "
          f"so every background segment stays its own stream (1 window each).")
    print(f"wrote {len(manifest)} streams, {len(pencereler)} non-overlapping windows -> {cikis}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
