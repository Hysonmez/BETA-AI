#!/usr/bin/env python3
"""Run the app's own OnnxDetector with a scene config on a few images.

Board (as root, from the folder that contains src/, configs/, models/):
    source /opt/t3-edgeai-env
    HOME=/home/gemstone python3 tools/board_detector_check.py \
        configs/scene.corridor.tidl.yaml out.json img1.jpg img2.jpg ...

Writes a JSON list {image, ms, detections:[{cls, conf, box}]} and prints a
one-line summary per image. Host-side CPU comparison: run the same script with
a CPU scene config (e.g. configs/scene.coco-demo.yaml pointed at
merged_best.onnx) or compare with ../scripts/compare_board_outputs.py.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from indoorguard.config import load_scene  # noqa: E402
from indoorguard.detector import OnnxDetector  # noqa: E402


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    scene = load_scene(sys.argv[1])
    out_path = sys.argv[2]
    m = scene.model
    det = OnnxDetector(
        m.path, scene.class_names, imgsz=m.imgsz, conf=m.conf, iou=m.iou,
        providers=m.providers, postproc=m.postproc, artifacts=m.artifacts,
        debug_level=0,
    )
    print(f"providers={det.providers} imgsz={m.imgsz} conf={m.conf}")
    results = []
    for p in sys.argv[3:]:
        img = cv2.imread(p)
        if img is None:
            print(f"skip unreadable {p}")
            continue
        det.detect(img)  # warm-up / first-call cost
        t0 = time.perf_counter()
        dets = det.detect(img)
        ms = (time.perf_counter() - t0) * 1000
        rows = [{"cls": scene.class_names[d.cls_id], "conf": round(float(d.score), 3),
                 "box": [round(float(v), 1) for v in d.box]} for d in dets]
        results.append({"image": Path(p).name, "ms": round(ms, 1), "detections": rows})
        print(f"{Path(p).name}: {ms:.1f} ms  " +
              ", ".join(f"{r['cls']}:{r['conf']}" for r in rows))
    Path(out_path).write_text(json.dumps(results, indent=1))
    print("DETECTOR_CHECK_DONE", len(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
