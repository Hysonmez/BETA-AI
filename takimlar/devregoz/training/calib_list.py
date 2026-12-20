"""Fixed INT8 calibration list: real s01b frames of all four boards and the empty table = 20.

    python3 training/calib_list.py --coco /veri/coco-v1 --cikti /veri/calib-v1.txt

--ek GLOB fills a group that has too few s01b frames from training frames
matching GLOB (e.g. "s01a_*_2*.jpg", real webcam cut-outs in new poses). Real s01b frames always come first.

Deterministic (sorted by SHA256, seed-free). Only training images; never s02/s03/s04.
Output lines: '<sha256>  train/<file>'. Its SHA256 goes to manifest egitim.kalibrasyon_listesi_sha256.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from _common import dataset, fail, sha256_bytes

COUNTS = {"zybo": 5, "nucleo": 5, "o1": 4, "uno": 4, "yok": 2}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--ek", help="file name pattern in train/ used only to fill missing places")
    a = ap.parse_args(argv)
    if a.cikti.exists():
        fail(f"{a.cikti} zaten var")
    pool = {b: [] for b in COUNTS}
    for p in sorted((a.coco / "train").glob("s01b_*.jpg")):
        _, boards = dataset.parse_name(p.stem, dataset.TRAIN_NAME)
        if len(boards) == 1 and boards[0] in pool:
            pool[boards[0]].append((sha256_bytes(p), p))
    extra = {b: [] for b in pool}
    for p in sorted((a.coco / "train").glob(a.ek)) if a.ek else []:
        session, boards = dataset.parse_name(p.stem, dataset.TRAIN_NAME)
        if session != "s01b" and len(boards) == 1 and boards[0] in extra:
            extra[boards[0]].append((sha256_bytes(p), p))
    chosen = []
    for b, need in COUNTS.items():
        ranked = sorted(pool[b]) + sorted(extra[b])
        if len(ranked) < need:
            fail(f"kalibrasyon için {b}: {len(ranked)} < {need} görüntü")
        chosen += ranked[:need]
    text = "".join(f"{h}  train/{p.name}\n" for h, p in chosen)
    a.cikti.write_text(text, encoding="utf-8")
    print(f"{len(chosen)} kare -> {a.cikti} sha256={hashlib.sha256(text.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
