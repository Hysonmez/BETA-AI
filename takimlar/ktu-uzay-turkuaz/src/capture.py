#!/usr/bin/env python3
"""Data collection with fixed exposure, previewed in the browser (headless board).

    sudo python3 src/capture.py --list                              # cameras and their controls
    sudo python3 src/capture.py --camera 0 --out test-seti/ornekler/vida --prefix referans --count 20
    # open http://<board-ip>:8081/ and press Kaydet (K) for each photo; files: referans_001.jpg ...

Numbering continues after existing files, so captures can be split over several sessions.
"""

from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gosterogret.camera import Camera  # noqa: E402

NAME_RE = re.compile(r"^[a-z0-9_-]+$")


def list_cameras():
    for dev in sorted(glob.glob("/dev/video*")):
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        ok = cap.isOpened() and cap.read()[0]
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) if ok else None
        cap.release()
        print(f"{dev}: {'frames OK ' + str(size) if ok else 'no frames (not a capture device?)'}")
        if ok:
            print(Camera(dev).list_controls())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--camera", default="0")
    ap.add_argument("--out")
    ap.add_argument("--prefix", default="referans", help="e.g. referans, sorgu_saglam, sorgu_kusurlu")
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--no-lock", action="store_true")
    a = ap.parse_args()
    if a.list:
        list_cameras()
        return
    if not a.out:
        ap.error("--out is required")
    if not NAME_RE.match(a.prefix):
        ap.error("prefix: only lowercase letters, digits, '-' and '_' (kontrol.py rule)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    existing = sorted(out.glob(f"{a.prefix}_[0-9][0-9][0-9].jpg"))
    n = int(existing[-1].stem.rsplit("_", 1)[1]) if existing else 0
    target = n + a.count

    from gosterogret.stream import WebUI
    cam = Camera(a.camera, a.width, a.height)
    if not a.no_lock:
        print("exposure lock:", cam.lock_exposure())
    ui = WebUI(port=a.port, buttons=(("save", "Kaydet", "k"), ("quit", "Bitir", "q")),
               title=f"Veri toplama · {out} · {a.prefix}")
    print(f"open http://<board-ip>:{a.port}/  ({n} existing, capturing up to {target})")
    msg = ""
    try:
        while n < target:
            frame = cam.read()
            cmd = ui.poll()
            if cmd:
                name, done = cmd
                if name == "save":
                    n += 1
                    path = out / f"{a.prefix}_{n:03d}.jpg"
                    cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    msg = f"kaydedildi: {path.name}"
                    print(msg, flush=True)
                elif name == "quit":
                    done.set()
                    break
            view = frame.copy()
            cv2.putText(view, f"{a.prefix} {n}/{target}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            ok, jpg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 80])
            ui.publish(jpg.tobytes(), f"{a.prefix}: {n}/{target}\n{msg}")
            if cmd:
                cmd[1].set()
    finally:
        cam.release()
        ui.close()
    print(f"done: {n} images with prefix {a.prefix} in {out}")


if __name__ == "__main__":
    main()
