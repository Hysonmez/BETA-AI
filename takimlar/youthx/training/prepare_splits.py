"""Validate physical train/calibration/test groups and assemble image trees."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil

SPLITS = ("egitim", "kalibrasyon", "test")
CLASSES = ("temiz", "kusurlu")
SUFFIXES = {".pgm", ".png", ".jpg", ".jpeg"}


def prepare(manifest, destination):
    if destination.exists():
        raise ValueError("Yeni ve boş bir çıktı yolu seçin")
    groups = {}
    digests = {}
    records = []
    counts = {(split, label): 0 for split in SPLITS for label in CLASSES}
    with manifest.open(newline="", encoding="utf-8-sig") as source:
        rows = csv.DictReader(source)
        if not {"path", "label", "group", "split"} <= set(rows.fieldnames or ()):
            raise ValueError("CSV sütunları: path, label, group, split")
        for number, row in enumerate(rows, 2):
            path = (manifest.parent / row["path"]).resolve()
            label, group, split = row["label"], row["group"].strip(), row["split"]
            if not path.is_file() or path.suffix.lower() not in SUFFIXES:
                raise ValueError(f"Satır {number}: görüntü dosyası bulunamadı veya biçim desteklenmiyor")
            if not group or split not in SPLITS or label not in CLASSES:
                raise ValueError(f"Satır {number}: geçersiz sınıf, grup veya küme")
            if groups.setdefault(group, split) != split:
                raise ValueError(f"Fiziksel grup birden çok kümeye dağıtılmış: {group}")
            with path.open("rb") as handle:
                digest = hashlib.sha256(handle.read()).hexdigest()
            if digests.setdefault(digest, split) != split:
                raise ValueError(f"Aynı görüntü birden çok kümeye dağıtılmış: {path}")
            counts[split, label] += 1
            records.append((path, label, split, number))
    if not all(counts.values()):
        raise ValueError("Eğitim, kalibrasyon ve testin her birinde iki sınıf da bulunmalı")
    for path, label, split, number in records:
        output = destination / split / "goruntuler" / label
        output.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, output / f"ornek_{number:05}{path.suffix.lower()}")
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        counts = prepare(args.manifest, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    for (split, label), count in counts.items():
        print(split, label, count)


if __name__ == "__main__":
    main()
