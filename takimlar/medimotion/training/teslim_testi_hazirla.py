"""Prepare the fixed, previously audited 493-image subset; never select by score.

External inputs are the frozen 666-image corpus, source manifest and COCO metadata.
The previous test-seti is preserved byte-for-byte as test-setleri/pilot8.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil

import cv2
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--coco-metadata", type=Path, required=True)
    parser.add_argument("--team", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    team = args.team
    audit_path = team / "docs/teslim-kanitlari/veri-koken-denetimi.json"
    allowed = set(load(audit_path)["source_separation_diagnostic"]["allowed_image_content_sha256"])
    assert len(allowed) == 493
    corpus = load(args.corpus / "annotations.json")
    sources = load(args.source_manifest)
    assert not allowed.intersection(row["sha256"] for row in sources["train"])
    by_hash = {row["sha256"]: row for row in sources["test"]}
    coco = load(args.coco_metadata)
    coco_images = {im["id"]: im for im in coco["images"]}
    licenses = {row["id"]: row for row in coco["licenses"]}
    images, rows, hashes = [], [], set()
    for im in corpus["images"]:
        path = args.corpus / "images" / im["file_name"]
        sha = digest(path)
        if sha not in allowed:
            continue
        assert sha not in hashes, "Duplicate image content"
        hashes.add(sha)
        assert Path(im["file_name"]).name == im["file_name"]
        arr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert arr is not None and arr.shape[:2] == (im["height"], im["width"])
        original = Path(by_hash[sha]["source"])
        family = "COCO val2017" if "/coco/" in original.as_posix() else (
            "Speed Bump v3" if "speed-bump-v3" in original.as_posix() else "RDD2022 D40")
        row = {"image_id": im["id"], "file_name": im["file_name"], "sha256": sha,
               "bytes": path.stat().st_size, "source_dataset": family,
               "original_file_name": original.name}
        if family == "COCO val2017":
            meta = coco_images[int(original.stem)]
            row["source_metadata"] = meta
            row["license"] = licenses[meta["license"]]
        else:
            row["license"] = {"name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"}
            row["source_url"] = ("https://doi.org/10.6084/m9.figshare.21431547.v1" if family == "RDD2022 D40"
                                 else "https://universe.roboflow.com/road-safety/speed-bump-tonyt/dataset/3")
        images.append(im)
        rows.append(row)
    assert hashes == allowed and len(images) == 493
    ids = {im["id"]: im for im in images}
    assert len(ids) == len(images)
    annotations = [ann for ann in corpus["annotations"] if ann["image_id"] in ids]
    assert len({ann["id"] for ann in annotations}) == len(annotations)
    boxes, positive = Counter(), Counter()
    per_image = {i: set() for i in ids}
    cats = {c["id"]: c["name"] for c in corpus["categories"]}
    for ann in annotations:
        im = ids[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        assert all(math.isfinite(v) for v in (x, y, w, h, ann["area"]))
        assert min(x, y) >= 0 and min(w, h) > 0
        assert x + w <= im["width"] + .02 and y + h <= im["height"] + .02
        assert abs(ann["area"] - w * h) <= .02
        boxes[cats[ann["category_id"]]] += 1
        per_image[ann["image_id"]].add(cats[ann["category_id"]])
    for labels in per_image.values():
        positive.update(labels)
    assert dict(boxes) == {"arac": 318, "cukur": 655, "kasis": 57}
    assert dict(positive) == {"arac": 80, "cukur": 361, "kasis": 52}

    target = team / "test-seti"
    pilot = team / "test-setleri/pilot8"
    assert not pilot.exists(), "Pilot archive already exists; refusing to overwrite"
    assert len(load(target / "annotations.json")["images"]) == 8
    pilot_hashes = {p.relative_to(target).as_posix(): digest(p) for p in target.rglob("*") if p.is_file()}
    pilot.parent.mkdir(exist_ok=True)
    target.rename(pilot)
    (target / "images").mkdir(parents=True)
    for im in images:
        shutil.copy2(args.corpus / "images" / im["file_name"], target / "images" / im["file_name"])
    (target / "siniflar.txt").write_text((pilot / "siniflar.txt").read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    save(target / "annotations.json", {"images": images, "annotations": annotations, "categories": corpus["categories"]})
    save(target / "kaynaklar.json", {"images": rows})
    checks = [f"{digest(p)}  {p.relative_to(target).as_posix()}" for p in sorted(target.rglob("*")) if p.is_file()]
    (target / "sha256.txt").write_text("\n".join(checks) + "\n", encoding="utf-8", newline="\n")
    assert all(digest(pilot / p) == sha for p, sha in pilot_hashes.items())
    report = {
        "images": len(images), "unique_content_hashes": len(hashes), "annotations": len(annotations),
        "positive_images": dict(positive), "boxes": dict(boxes),
        "source_dataset_images": dict(Counter(r["source_dataset"] for r in rows)),
        "source_license_names": dict(Counter(r["license"]["name"] for r in rows)),
        "image_bytes": sum(r["bytes"] for r in rows), "decode_dimension_bbox_errors": 0,
        "image_and_annotation_records_unchanged_from_frozen_corpus": True,
        "matches_original_493_hash_allowlist": True,
        "overlap_with_new_training_source_manifest": 0,
        "selection_policy": "Existing source/content exclusion allowlist; no prediction or score filtering.",
        "selection_audit_sha256": digest(audit_path),
        "source_annotations_sha256": digest(args.corpus / "annotations.json"),
        "source_manifest_sha256": digest(args.source_manifest),
        "pilot8_file_sha256": pilot_hashes,
        "independent_final_test": False,
        "limits": ["Already used for final model selection; not a new blind or field test.",
                   "Near duplicates, pretraining exposure and scene correlations are not ruled out.",
                   "Sources may label only their target classes; cross-class completeness is unverified.",
                   "No full manual box, personal-data or per-image rights clearance has been completed.",
                   "No new board accuracy/FPS measured during preparation."]}
    save(team / "docs/teslim-kanitlari/test493-hazirlama-denetimi.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "pilot8_file_sha256"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
