"""H01: camera capture test on O1 with the demo's own Camera class (no model needed).

    sudo su; source /opt/t3-edgeai-env
    PYTHONPATH=src python3 scripts/kamera_test.py --kamera /dev/v4l/by-id/<id>-video-index0 --cikti ~/h01

Counts new frames for --saniye after the first one. PASS: >= 95 % of 30 FPS, one open, no read error, no
wrong-size frame, FOURCC MJPG. Writes h01.json plus first/last frame (focus and framing check by eye).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from devregoz import camera, camera_ctrl, log  # noqa: E402

MIN_RATIO = 0.95


def verdict(frames: int, seconds: float, info: camera.CameraInfo) -> dict:
    need = int(MIN_RATIO * camera.FPS * seconds)
    checks = {"kare_yeterli": frames >= need, "tek_acilis": info.opens == 1, "okuma_hatasi_yok": info.read_errors == 0,
              "boyut_dogru": info.bad_shape == 0, "mjpg": info.fourcc == "MJPG"}
    return {"kare": frames, "gereken": need, "kontroller": checks, "pass": all(checks.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kamera", required=True)
    ap.add_argument("--saniye", type=float, default=60.0)
    ap.add_argument("--backend", choices=("auto", "gst", "v4l2", "any"), default="auto")
    ap.add_argument("--cikti", type=Path, required=True)
    a = ap.parse_args(argv)
    import cv2

    a.cikti.mkdir(parents=True, exist_ok=False)
    log.setup("INFO", a.cikti / "log.txt")
    cam = camera.Camera(a.kamera, a.backend, on_open=camera_ctrl.relock)
    try:
        first, seq0, _ = cam.latest(0, 10.0)
        if first is None:
            print("FAIL H01: 10 s içinde kare yok", file=sys.stderr)
            return 1
        cv2.imwrite(str(a.cikti / "ilk.jpg"), first)
        end, seq, last = time.monotonic() + a.saniye, seq0, first
        while time.monotonic() < end:
            frame, new_seq, _ = cam.latest(seq, 0.5)
            if frame is not None:
                last, seq = frame, new_seq
        cv2.imwrite(str(a.cikti / "son.jpg"), last)
    finally:
        cam.close()
    result = {"saniye": a.saniye, **verdict(seq - seq0, a.saniye, cam.info), "kamera": vars(cam.info)}
    (a.cikti / "h01.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("PASS H01" if result["pass"] else "FAIL H01")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
