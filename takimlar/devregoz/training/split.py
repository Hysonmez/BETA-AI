"""Selected YOLO sessions -> COCO train/val with leakage checks.

    python3 training/split.py --egitim /veri/secili/s01a /veri/secili/s01b --dogrulama /veri/secili/s02 \
        --cikti /veri/coco-v1

Smoke mode (before a validation session exists): `--duman-dev N` moves N train images (lowest SHA256 first,
deterministic) to val. The output is marked "duman": true and must never be used for V1 or thresholds.

Each input folder uses the test-set layout (goruntuler/*.jpg, etiketler/*.txt, 720x720).
Rules: train accepts only s01a/s01b, val only s02; s03 and s04 never appear.
Exact duplicates (SHA256) and near duplicates (dHash distance <= NEAR_DUP_BITS) across train/val
stop the run. COCO category ids are 1..6 for model labels 0..5. The output folder must not exist.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from _common import CLASSES, dataset, dhash, fail, hamming, sha256_bytes

NEAR_DUP_BITS = 4
ALLOWED = {"train": ("s01a", "s01b"), "val": ("s02",)}


def collect(dirs: List[Path], split: str) -> List[Tuple[Path, Path, str, Tuple[str, ...]]]:
    items = []
    for d in dirs:
        lab_dir = d / "etiketler"
        for img in sorted((d / "goruntuler").glob("*.jpg")):
            session, boards = dataset.parse_name(img.stem, dataset.TRAIN_NAME)
            if session not in ALLOWED[split]:
                fail(f"{img.name}: oturum {session} {split} için yasak (izinli {ALLOWED[split]})")
            items.append((img, lab_dir / f"{img.stem}.txt", session, boards))
    return items


def to_coco(items, split: str, out: Path, start_ann: int) -> Tuple[dict, int, Counter]:
    images, anns, hist = [], [], Counter()
    k = start_ann
    for i, (img, lab, _, boards) in enumerate(items, 1):
        w, h = dataset.jpeg_size(img)
        if (w, h) != (720, 720):
            fail(f"{img.name} {w}x{h}, 720x720 bekleniyor")
        gt = dataset.parse_label(lab, w, h, len(CLASSES))
        if (boards == ("yok",)) != (gt.shape[0] == 0):
            fail(f"{img.name}: 'yok' <=> boş etiket kuralı bozuk")
        shutil.copy2(img, out / split / img.name)
        images.append({"id": i, "file_name": img.name, "width": w, "height": h})
        for c, x1, y1, x2, y2 in gt:
            anns.append({"id": k, "image_id": i, "category_id": int(c) + 1, "iscrowd": 0,
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1)})
            hist[CLASSES[int(c)]] += 1
            k += 1
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)]
    return {"info": {"description": f"devregoz {split}"}, "images": images, "annotations": anns,
            "categories": cats}, k, hist


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--egitim", type=Path, nargs="+", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dogrulama", type=Path, nargs="+")
    g.add_argument("--duman-dev", type=int, metavar="N", help="smoke run only: N train images become val")
    ap.add_argument("--cikti", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cikti.exists():
        fail(f"{a.cikti} zaten var; yeni sürüm dizini ver (üstüne yazma yok)")
    smoke = a.duman_dev is not None
    if smoke:
        train = sorted(collect(a.egitim, "train"), key=lambda it: sha256_bytes(it[0]))
        if not 0 < a.duman_dev < len(train):
            fail(f"--duman-dev 1..{len(train) - 1} olmalı")
        splits = {"train": train[a.duman_dev:], "val": train[:a.duman_dev]}
    else:
        splits = {"train": collect(a.egitim, "train"), "val": collect(a.dogrulama, "val")}
    if not splits["train"] or not splits["val"]:
        fail("train ve val boş olamaz")
    names = [p.name for s in splits.values() for p, *_ in s]
    dup_names = [n for n, c in Counter(names).items() if c > 1]
    if dup_names:
        fail(f"aynı dosya adı birden çok kez: {dup_names[:5]}")
    hashes: Dict[str, Tuple[str, str]] = {}
    for split, items in splits.items():
        for img, *_ in items:
            h = sha256_bytes(img)
            if h in hashes:
                fail(f"aynı içerik: {img.name} ({split}) == {hashes[h][0]} ({hashes[h][1]})")
            hashes[h] = (img.name, split)
    val_hash = [(img.name, dhash(img)) for img, *_ in splits["val"]]
    for img, *_ in splits["train"]:
        d = dhash(img)
        for name, v in val_hash:
            if hamming(d, v) <= NEAR_DUP_BITS:
                fail(f"yakın kopya train/val: {img.name} ~ {name}")
    a.cikti.mkdir(parents=True)
    (a.cikti / "annotations").mkdir()
    ann_id, summary = 1, {}
    for split, items in splits.items():
        (a.cikti / split).mkdir()
        coco, ann_id, hist = to_coco(items, split, a.cikti, ann_id)
        (a.cikti / "annotations" / f"instances_{split}.json").write_text(json.dumps(coco), encoding="utf-8")
        missing = [c for c in CLASSES if hist[c] == 0]
        summary[split] = {"images": len(items), "boxes": dict(hist), "missing_classes": missing,
                          "negatives": sum(1 for *_, b in items if b == ("yok",))}
    (a.cikti / "veri.sha256").write_text("".join(f"{h}  {n}\n" for h, (n, _) in sorted(hashes.items())),
                                          encoding="utf-8")
    summary["duman"] = smoke
    (a.cikti / "ozet.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["train"]["missing_classes"] and not smoke:
        fail(f"train setinde sınıf yok: {summary['train']['missing_classes']}", 3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
