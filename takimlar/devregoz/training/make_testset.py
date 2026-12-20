"""Build the official test set (s03) into a NEW folder and validate it like the evaluator does.

    python3 training/make_testset.py --girdi /veri/secili/s03 --cikti /veri/test-v1 --egitim-veri /veri/coco-v1

The candidate is assembled in a temporary sibling folder, validated with devregoz.dataset (720 JPEG,
names, labels, 'yok' <=> empty), checked against train/val hashes and near duplicates, limited to
500 images, and only then renamed to --cikti. Prints the count for manifest test_set.count.
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from _common import CLASSES, dataset, dhash, fail, hamming, sha256_bytes
from split import NEAR_DUP_BITS

MAX_IMAGES = 500


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--girdi", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--egitim-veri", type=Path, required=True, help="split.py output (train/val images)")
    a = ap.parse_args(argv)
    if a.cikti.exists():
        fail(f"{a.cikti} zaten var")
    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".testset-", dir=a.cikti.parent))
    try:
        (tmp / "goruntuler").mkdir()
        (tmp / "etiketler").mkdir()
        (tmp / "siniflar.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
        images = sorted((a.girdi / "goruntuler").glob("*.jpg"))
        for img in images:
            if not img.stem.startswith("s03_"):
                fail(f"test seti yalnız s03 içerir: {img.name}")
            shutil.copy2(img, tmp / "goruntuler" / img.name)
            shutil.copy2(a.girdi / "etiketler" / f"{img.stem}.txt", tmp / "etiketler" / f"{img.stem}.txt")
        samples = dataset.load(tmp, len(CLASSES))
        if len(samples) > MAX_IMAGES:
            fail(f"{len(samples)} > {MAX_IMAGES} görüntü")
        train_imgs = [p for split in ("train", "val") for p in sorted((a.egitim_veri / split).glob("*.jpg"))]
        train_sha = {sha256_bytes(p): p.name for p in train_imgs}
        train_dh = [(p.name, dhash(p)) for p in train_imgs]
        for s in samples:
            if sha256_bytes(s.image) in train_sha:
                fail(f"SIZINTI: {s.image.name} eğitim/doğrulamada da var")
            d = dhash(s.image)
            near = [n for n, v in train_dh if hamming(d, v) <= NEAR_DUP_BITS]
            if near:
                fail(f"SIZINTI (yakın kopya): {s.image.name} ~ {near[:3]}")
        tmp.rename(a.cikti)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    by = Counter(s.subset for s in samples)
    print(f"test-seti: {len(samples)} görüntü; {dict(by)} "
          f"negatif={by['negatif']} -> manifest test_set.count={len(samples)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
