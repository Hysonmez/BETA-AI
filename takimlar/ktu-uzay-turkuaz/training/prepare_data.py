#!/usr/bin/env python3
"""Downloads VisA and writes data/splits.json (PC only).

Split is by CATEGORY: the --holdout categories never enter distillation and are used only for
few-shot validation. Categories that resemble our test-seti products go to --exclude and are
dropped entirely, so the products in test-seti/ are never seen in training or calibration.

    python3 training/prepare_data.py --data-dir data [--extra-dir own_photos] [--exclude pcb1,pcb2,pcb3]
"""

import argparse
import json
import tarfile
import urllib.request
from pathlib import Path

from data import (DEFAULT_HOLDOUT, VISA_CATEGORIES, VISA_SPLIT_URL, VISA_URL, list_images,
                  read_visa_split)


def download(url, dest: Path):
    if dest.exists():
        print("exists:", dest)
        return
    print("downloading", url)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--holdout", default=",".join(DEFAULT_HOLDOUT))
    ap.add_argument("--exclude", default="", help="categories removed completely (resemble test products)")
    ap.add_argument("--extra-dir", action="append", default=[],
                    help="folder of the team's own unlabelled photos (never test-seti products)")
    a = ap.parse_args()
    holdout = [c for c in a.holdout.split(",") if c]
    exclude = [c for c in a.exclude.split(",") if c]
    for c in holdout + exclude:
        if c not in VISA_CATEGORIES:
            raise SystemExit(f"unknown VisA category {c}")
    a.data_dir.mkdir(parents=True, exist_ok=True)

    tar = a.data_dir / "VisA_20220922.tar"
    visa = a.data_dir / "VisA"
    download(VISA_URL, tar)
    if not visa.exists():
        print("extracting ...")
        visa.mkdir()
        with tarfile.open(tar) as t:
            t.extractall(visa)
    # the tar may or may not have a top folder; find the folder that holds the categories
    root = next((p.parent for p in visa.rglob("image_anno.csv")), None)
    root = root.parent if root is not None else visa
    if not (root / "candle").is_dir():
        raise SystemExit(f"cannot find category folders under {visa}")
    split_csv = next(iter(root.rglob("1cls.csv")), None)
    if split_csv is None:
        split_csv = a.data_dir / "1cls.csv"
        download(VISA_SPLIT_URL, split_csv)
    rows = read_visa_split(root, split_csv)

    train = [r["path"] for r in rows
             if r["object"] not in holdout + exclude and r["label"] == 0]
    for d in a.extra_dir:
        imgs = list_images(Path(d))
        print(f"extra images from {d}: {len(imgs)}")
        train += imgs
    holdout_sets = {}
    for c in holdout:
        holdout_sets[c] = {
            "ref": sorted(r["path"] for r in rows if r["object"] == c and r["split"] == "train" and r["label"] == 0),
            "test": sorted([r["path"], r["label"]] for r in rows if r["object"] == c and r["split"] == "test"),
        }
    out = {"visa_root": str(root), "holdout": holdout, "exclude": exclude,
           "train": sorted(train), "holdout_sets": holdout_sets}
    (a.data_dir / "splits.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"train images: {len(train)}")
    for c, s in holdout_sets.items():
        print(f"holdout {c}: ref {len(s['ref'])}, test {len(s['test'])} "
              f"(defect {sum(l for _, l in s['test'])})")
    print("written", a.data_dir / "splits.json")


if __name__ == "__main__":
    main()
