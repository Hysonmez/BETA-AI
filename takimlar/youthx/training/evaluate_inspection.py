"""Measure surface rejection, localization and defect labels on separate samples."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "src"))

from youthx.inspection import box_iou
from youthx.references import ReferenceModel, load_photos, region_bounds

MIN_IOU = 0.50


def evaluate(references, testing):
    if not references or not testing:
        raise ValueError("Reference and test sets both need labeled photos.")
    if len({photo.source for photo in (*references, *testing)}) != 1:
        raise ValueError("Evaluate camera and synthetic photos in separate runs.")
    shared_groups = {photo.group for photo in references} & {photo.group for photo in testing}
    if shared_groups:
        raise ValueError(f"Move shared sample groups into one split: {', '.join(sorted(shared_groups))}")
    known_pixels = {hashlib.sha256(photo.pixels.tobytes()).digest() for photo in references}
    if any(hashlib.sha256(photo.pixels.tobytes()).digest() in known_pixels for photo in testing):
        raise ValueError("Identical photos appear in both splits.")
    model = ReferenceModel(references)
    if not model.ready:
        raise ValueError("The reference split needs at least three clean fabric and three background photos.")
    results = []
    for photo in sorted(testing, key=lambda item: (item.group, item.label, hashlib.sha256(item.pixels.tobytes()).digest())):
        state = model.target(photo.pixels)
        defects, _ = model.inspect(photo.pixels) if state == "fabric" else ([], None)
        nearest, iou = None, 0.0
        if photo.box:
            for defect in defects:
                overlap = box_iou(region_bounds(defect.region), photo.box)
                if overlap > iou:
                    nearest, iou = defect, overlap
        results.append({
            "group": photo.group,
            "label": photo.label,
            "surface": state,
            "boxes": [region_bounds(defect.region) for defect in defects],
            "predicted_type": nearest.kind if nearest and nearest.matched else None,
            "iou": iou,
        })
    marked = [result for result in results if result["label"] not in ("fabric", "background")]
    per_type = {}
    for label in sorted({result["label"] for result in marked}):
        examples = [result for result in marked if result["label"] == label]
        per_type[label] = {
            "examples": len(examples),
            "localized": sum(result["iou"] >= MIN_IOU for result in examples),
            "typed": sum(result["iou"] >= MIN_IOU and result["predicted_type"] == label for result in examples),
        }
    return {
        "source": testing[0].source,
        "examples": len(results),
        "surface_states": dict(Counter(result["surface"] for result in results)),
        "target_frames_accepted": sum(result["label"] != "background" and result["surface"] == "fabric"
                                      for result in results),
        "target_frames": sum(result["label"] != "background" for result in results),
        "non_target_frames_rejected": sum(result["label"] == "background" and result["surface"] != "fabric"
                                          for result in results),
        "non_target_frames": sum(result["label"] == "background" for result in results),
        "clean_false_alarms": sum(bool(result["boxes"]) for result in results if result["label"] == "fabric"),
        "clean_frames": sum(result["label"] == "fabric" for result in results),
        "iou_threshold": MIN_IOU,
        "defects": per_type,
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", choices=("camera", "synthetic"), default="camera")
    args = parser.parse_args()
    try:
        report = evaluate(list(load_photos(args.references, args.source)), list(load_photos(args.test, args.source)))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, indent=2))


if __name__ == "__main__":
    main()
