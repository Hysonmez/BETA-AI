"""Ölçüm düzlemindeki iki noktadan yerel ölçek hesaplar.

Kaynak: origin/feature/ai-vision src/vision/calibrate.py
validated alanı bu araçta true yapılmaz. Ölçü doğrulanmadan gap_mm üretilmez.
OpenCV Apache-2.0, NumPy BSD-3-Clause.
"""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def scale(points, mm):
    distance = float(np.linalg.norm(np.subtract(*points)))
    if distance < 20 or mm <= 0:
        raise ValueError("reference too short")
    return mm / distance


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("mm", type=float)
    p.add_argument("output")
    a = p.parse_args()
    f = cv.imread(a.image)
    points = []
    if f is None:
        raise ValueError(a.image)
    cv.namedWindow("reference")
    cv.setMouseCallback("reference", lambda e, x, y, flags, param: points.append((x, y)) if e == cv.EVENT_LBUTTONDOWN else None)
    while len(points) < 2:
        cv.imshow("reference", f)
        if cv.waitKey(20) == 27:
            raise SystemExit()
    cv.destroyAllWindows()

    def roi(title):
        x, y, w, h = map(int, cv.selectROI(title, f))
        cv.destroyAllWindows()
        if w * h == 0:
            raise SystemExit("cancelled")
        return [x, y, x + w, y + h]

    cfg = json.loads(Path("configs/vision.json").read_text())
    cfg["size"] = list(f.shape[1::-1])
    cfg["session_id"] = Path(a.image).stem
    for k, v in cfg["slots"].items():
        v["roi"] = roi(k)
    cfg["calibration"] = dict(
        size=cfg["size"],
        strip=roi("bearing gap"),
        validated=False,
        points=points,
        reference_mm=a.mm,
        mm_per_px=scale(points, a.mm),
    )
    with open(a.output, "x") as h:
        json.dump(cfg, h, indent=2)
