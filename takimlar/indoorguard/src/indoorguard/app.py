"""Flask front end: MJPEG stream for the laptop, JSON status for automation.

The board runs this headless. Nothing is drawn to a local window, so the same
process works over SSH with only the stream and the JSON endpoint consumed
remotely.
"""

from __future__ import annotations

import argparse
import threading
import time

import cv2
from flask import Flask, Response, jsonify

from .capture import open_source
from .config import load_scene
from .detector import OnnxDetector
from .render import draw_overlay
from .risk import RiskEngine
from .tracker import IoUTracker

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>IndoorGuard AI</title>
<style>
 body{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif}
 header{padding:10px 16px;font-size:15px;letter-spacing:.04em}
 img{width:100%;max-width:1280px;display:block;margin:0 auto}
 #s{padding:6px 16px;font-family:ui-monospace,monospace;font-size:13px;color:#9c9}
</style></head>
<body>
<header>IndoorGuard AI &mdash; canli akis</header>
<img src="/stream" alt="stream">
<div id="s">connecting...</div>
<script>
setInterval(async () => {
  try {
    const r = await fetch('/status'); const j = await r.json();
    document.getElementById('s').textContent =
      `${j.level} | ${j.class_name || '-'} | growth ${j.growth.toFixed(2)}/s | ` +
      `ttc ${j.ttc ? j.ttc.toFixed(1) + 's' : '-'} | ${j.fps.toFixed(0)} fps`;
  } catch (e) {}
}, 500);
</script>
</body></html>"""


class Pipeline:
    def __init__(self, scene, source) -> None:
        self.scene = scene
        self.source = source
        self.detector = OnnxDetector(
            scene.model.path,
            scene.class_names,
            imgsz=scene.model.imgsz,
            conf=scene.model.conf,
            iou=scene.model.iou,
            providers=scene.model.providers,
            postproc=scene.model.postproc,
            artifacts=scene.model.artifacts,
            debug_level=scene.model.debug_level,
        )
        self.tracker = IoUTracker()
        self.risk = RiskEngine(scene.risk, scene.class_names, scene.zone_polygon)

        self.lock = threading.Lock()
        self.latest_jpeg: bytes | None = None
        self.status: dict = {
            "level": "clear", "class_name": None, "growth": 0.0,
            "ttc": None, "fps": 0.0, "tracks": 0, "objects_in_zone": 0,
        }
        self.running = False
        self._thread: threading.Thread | None = None

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        self.source.release()

    # -- worker ------------------------------------------------------------
    def _loop(self) -> None:
        period = 1.0 / max(self.source.fps, 1.0)
        smoothed_fps = 0.0

        while self.running:
            started = time.monotonic()
            frame = self.source.read()
            if frame is None:
                time.sleep(period)
                continue

            now = time.monotonic()
            height, width = frame.shape[:2]
            detections = self.detector.detect(frame)
            self.tracker.update(detections, now)
            confirmed = self.tracker.confirmed(self.scene.risk.min_hits)
            assessment = self.risk.evaluate(confirmed, now, (width, height))

            elapsed = time.monotonic() - started
            instant = 1.0 / elapsed if elapsed > 1e-6 else 0.0
            smoothed_fps = instant if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * instant

            vis = draw_overlay(
                frame, confirmed, assessment, self.scene.zone_polygon,
                self.scene.class_names, smoothed_fps,
            )
            ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                continue

            with self.lock:
                self.latest_jpeg = buf.tobytes()
                self.status = {
                    "level": assessment.level,
                    "class_name": assessment.class_name,
                    "growth": round(assessment.growth, 3),
                    "ttc": round(assessment.ttc, 2) if assessment.ttc else None,
                    "fps": round(smoothed_fps, 1),
                    "tracks": len(confirmed),
                    "objects_in_zone": assessment.objects_in_zone,
                    "held": assessment.held,
                }

            remaining = period - (time.monotonic() - started)
            if remaining > 0:
                time.sleep(remaining)


def create_app(scene, source) -> Flask:
    app = Flask(__name__)
    pipeline = Pipeline(scene, source)

    @app.get("/")
    def index() -> str:
        return PAGE

    @app.get("/status")
    def status():
        with pipeline.lock:
            return jsonify(pipeline.status)

    @app.get("/healthz")
    def healthz():
        return {"ok": True, "scene": scene.name}

    @app.get("/stream")
    def stream() -> Response:
        def generate():
            while True:
                with pipeline.lock:
                    jpeg = pipeline.latest_jpeg
                if jpeg is None:
                    time.sleep(0.05)
                    continue
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                time.sleep(1 / 30)

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    pipeline.start()
    app.config["PIPELINE"] = pipeline
    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="IndoorGuard AI viewer")
    parser.add_argument("--config", default="configs/scene.corridor.yaml")
    parser.add_argument("--source", default=None,
                        help="webcam | folder of jpgs | video file (default: camera in config)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    scene = load_scene(args.config)
    source = open_source(args.source, scene)
    app = create_app(scene, source)

    print(f"scene   : {scene.name}")
    print(f"model   : {scene.model.path}")
    print(f"source  : {args.source or 'camera ' + str(scene.camera_index)}")
    print(f"listening on http://{args.host}:{args.port}")
    try:
        app.run(host=args.host, port=args.port, threaded=True)
    finally:
        app.config["PIPELINE"].stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
