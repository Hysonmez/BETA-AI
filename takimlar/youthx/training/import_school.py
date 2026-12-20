"""Import YouthX phone submissions without mixing physical pieces across splits."""
import argparse
import base64
from collections import Counter
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import tempfile

from PIL import Image

CLASSES = {"fabric": "temiz", "defect": "kusurlu", "background": "kumas-yok"}
LABELS = {"oil", "discoloration", "hole", "scratch", "texture", "foreign_object", "other"}
PIECE = re.compile(r"K[0-9]{2,4}")
SAMPLE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
MAX_LINE = 575_000


def split_map(calibration, test):
    if set(calibration) & set(test) or not all(PIECE.fullmatch(group) for group in (*calibration, *test)):
        raise ValueError("Kalibrasyon ve test için farklı geçerli kumaş kodları kullanın.")
    return {**{group: "kalibrasyon" for group in calibration}, **{group: "test" for group in test}}


def parse_row(row):
    sample, group, kind = row["id"], row["group"], row["kind"]
    if not SAMPLE.fullmatch(sample) or not PIECE.fullmatch(group) or kind not in CLASSES:
        raise ValueError("Numune kodu, kumaş kodu veya sınıf geçersiz.")
    raw = base64.b64decode(row["image"], validate=True)
    if len(raw) > 400_000:
        raise ValueError("JPEG fotoğraf boyutu geçersiz.")
    with Image.open(BytesIO(raw)) as image:
        width, height = image.size
        if (image.format != "JPEG" or min(width, height) < 80 or max(width, height) > 1280 or
                (width, height) != (row["width"], row["height"])):
            raise ValueError("JPEG boyutu kayıttakiyle eşleşmiyor.")
        image.verify()
    if not isinstance(row["boxes"], list) or len(row["boxes"]) > 12:
        raise ValueError("Kutu listesi geçersiz.")
    boxes = []
    for mark in row["boxes"]:
        label, coords = mark["label"], mark["box"]
        if label not in LABELS or len(coords) != 4 or any(type(n) is not int or not 0 <= n <= 10000 for n in coords):
            raise ValueError("Kutu veya kusur sınıfı geçersiz.")
        left, top, right, bottom = coords
        if right - left < 30 or bottom - top < 30:
            raise ValueError("Kusur kutusu çok küçük.")
        boxes.append({"label": label, "box_10000": coords, "box_xyxy": [
            left * width // 10000, top * height // 10000,
            (right * width + 9999) // 10000, (bottom * height + 9999) // 10000,
        ]})
    if bool(boxes) != (kind == "defect"):
        raise ValueError("Fotoğraf sınıfı ile işaretler uyuşmuyor.")
    return sample, group, kind, raw, boxes


def import_dataset(source, destination, splits):
    if destination.exists():
        raise ValueError("Yeni bir çıktı dizini seçin.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".school-", dir=destination.parent))
    counts, groups, images, ids = Counter(), set(), {}, set()
    try:
        with (source.open("rb") as stream, (stage / "kusurlar.jsonl").open("w", encoding="utf-8") as annotations,
              (stage / "setler.csv").open("w", encoding="utf-8", newline="") as manifest):
            writer = csv.writer(manifest)
            writer.writerow(("path", "label", "group", "split"))
            line_number = 0
            while line := stream.readline(MAX_LINE + 1):
                line_number += 1
                try:
                    if len(line) > MAX_LINE:
                        raise ValueError("Dosya satırı boyut sınırını aşıyor.")
                    data = json.loads(line)
                    sample, group, kind, raw, boxes = parse_row(data)
                    digest = hashlib.sha256(raw).digest()
                    if sample in ids:
                        raise ValueError("Aynı gönderim kimliği birden çok kez kullanılmış.")
                    ids.add(sample)
                    if digest in images:
                        if images[digest] != group:
                            raise ValueError("Aynı fotoğraf iki farklı kumaş koduyla etiketlenmiş.")
                        counts["tekrar_atlandi"] += 1
                        continue
                    images[digest] = group
                    groups.add(group)
                    split = splits.get(group, "egitim")
                    label = CLASSES[kind]
                    relative = Path("yuzey-referansi" if kind == "background" else split) / (
                        "" if kind == "background" else f"goruntuler/{label}") / f"{sample}.jpg"
                    path = stage / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(raw)
                    if kind != "background":
                        writer.writerow((relative.as_posix(), label, group, split))
                    mark = {"path": relative.as_posix(), "source": "phone", "id": sample,
                            "group": group, "split": split, "kind": kind,
                            "width": data["width"], "height": data["height"], "boxes": boxes}
                    annotations.write(json.dumps(mark, ensure_ascii=False) + "\n")
                    counts[f"{split}/{label}"] += 1
                except (KeyError, TypeError, ValueError, OSError) as error:
                    raise ValueError(f"Satır {line_number}: {error}") from error
        if not counts:
            raise ValueError("İçe aktarılacak fotoğraf yok.")
        absent = set(splits) - groups
        if absent:
            raise ValueError(f"Arşivde olmayan kumaş kodları: {', '.join(sorted(absent))}")
        stage.rename(destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Ekip arşivinden indirilen JSONL")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--calibration-group", action="append", default=[])
    parser.add_argument("--test-group", action="append", default=[])
    args = parser.parse_args()
    try:
        counts = import_dataset(args.source, args.destination, split_map(args.calibration_group, args.test_group))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    for label, count in sorted(counts.items()):
        print(label, count)


if __name__ == "__main__":
    main()
