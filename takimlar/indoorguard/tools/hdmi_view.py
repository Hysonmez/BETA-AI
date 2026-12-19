#!/usr/bin/env python3
"""IndoorGuard live viewer on the board's own HDMI screen, with scores.

Runs the same pipeline as indoorguard.app (OnnxDetector -> IoUTracker ->
RiskEngine -> draw_overlay) but shows the result in a full-screen OpenCV
window instead of the Flask stream, and adds what the stream does not show:

  * the confidence score of every detection next to its box,
  * near-threshold candidates (score between --show-below and the scene conf)
    in grey with a "?" so you can see bags that are *almost* detected;
    these are only drawn, they never reach the tracker / risk logic,
  * a CSV log of every detection (time, class, score, box) for later review,
  * a terminal summary every 2 s (fps, level, best bag score).

Board (as root, from the folder that contains src/, configs/, models/, tools/):
    source /opt/t3-edgeai-env
    env HOME=/home/gemstone DISPLAY=:0 XAUTHORITY=/var/run/lightdm/root/:0 \
        python3 tools/hdmi_view.py --config configs/scene.corridor.tidl.yaml

Keys in the window: q or Esc = quit, f = toggle full screen, s = save a snapshot.
Laptop test without a camera:  --source <folder of jpgs | video file> --no-window

Browser mode (no HDMI screen, no flask needed -- Python standard library only):
    python3 tools/hdmi_view.py --config configs/scene.corridor.tidl.yaml --http-port 8090
  then open http://<board-ip>:8090 on the laptop. Stop with Ctrl+C in the
  terminal. /status gives JSON (level, fps, every detection with its score).
"""
from __future__ import annotations

import argparse
import csv
import json
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from indoorguard.capture import DirectorySource, VideoSource  # noqa: E402
from indoorguard.config import load_scene  # noqa: E402
from indoorguard.detector import OnnxDetector  # noqa: E402
from indoorguard.render import draw_overlay  # noqa: E402
from indoorguard.risk import RiskEngine  # noqa: E402
from indoorguard.tracker import IoUTracker  # noqa: E402

WINDOW = "IndoorGuard"
GREEN = (90, 220, 90)
GREY = (150, 150, 150)


class Camera:
    """V4L2 webcam with MJPG (needed for 1280x720@30 over USB 2) and warm-up."""

    def __init__(self, index: int, width: int, height: int, fps: int, warmup_s: float) -> None:
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"cannot open camera /dev/video{index}. Check `v4l2-ctl --list-devices` "
                "and camera.index in the scene YAML (video0/video1 on this board are the "
                "wave5 video codec, not a camera)."
            )
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.fps = float(fps)
        got_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        got_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"camera  : /dev/video{index} {got_w}x{got_h} (asked {width}x{height}@{fps})")
        t_end = time.monotonic() + warmup_s  # first frames are blurred / badly exposed
        while time.monotonic() < t_end:
            self.cap.read()

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        self.cap.release()


def open_frames(args, scene):
    if args.source in (None, "webcam", "camera"):
        index = scene.camera_index if args.camera_index is None else args.camera_index
        width = args.width or scene.frame_width
        height = args.height or scene.frame_height
        return Camera(index, width, height, scene.fps, args.warmup)
    path = Path(args.source)
    if path.is_dir():
        return DirectorySource(path, fps=args.replay_fps)
    if path.is_file():
        return VideoSource(path)
    raise RuntimeError(f"source not found: {args.source}")


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>IndoorGuard</title>
<style>
 body{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif}
 header{padding:8px 14px;font-size:15px}
 img{width:100%;max-width:1280px;display:block;margin:0 auto}
 #s{padding:6px 14px;font-family:ui-monospace,monospace;font-size:14px;color:#9c9;white-space:pre}
</style></head><body>
<header>IndoorGuard &mdash; canli goruntu (TIDL)</header>
<img src="/stream" alt="stream">
<div id="s">baglaniyor...</div>
<script>
setInterval(async () => {
  try {
    const j = await (await fetch('/status')).json();
    const d = j.detections.map(x => (x.above ? '' : '? ') + x.cls + ' ' + x.score.toFixed(2)).join(', ');
    document.getElementById('s').textContent =
      `${j.level} | ${j.fps.toFixed(1)} fps | kare ${j.frame} | en iyi canta (2 sn) ${j.best_bag_2s ? j.best_bag_2s.toFixed(2) : '-'}\n${d || '(tespit yok)'}`;
  } catch (e) {}
}, 500);
</script></body></html>"""


class Shared:
    """Latest JPEG + status, shared between the pipeline loop and HTTP threads."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.seq = 0
        self.status: dict = {"level": "starting", "fps": 0.0, "frame": 0,
                             "best_bag_2s": None, "detections": []}
        self.stop = threading.Event()


def start_http(shared: Shared, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:  # keep the terminal for the pipeline summary
            pass

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", PAGE.encode())
            elif self.path == "/status":
                with shared.lock:
                    body = json.dumps(shared.status).encode()
                self._send(200, "application/json", body)
            elif self.path == "/snapshot.jpg":
                with shared.lock:
                    jpeg = shared.jpeg
                if jpeg is None:
                    self._send(503, "text/plain", b"no frame yet")
                else:
                    self._send(200, "image/jpeg", jpeg)
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = -1
                try:
                    while not shared.stop.is_set():
                        with shared.lock:
                            jpeg, seq = shared.jpeg, shared.seq
                        if jpeg is None or seq == last:
                            time.sleep(0.01)
                            continue
                        last = seq
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self._send(404, "text/plain", b"not found")

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def draw_scores(img, detections, class_names, conf):
    for d in detections:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        name = class_names[d.cls_id] if 0 <= d.cls_id < len(class_names) else "?"
        if d.score >= conf:
            color, text = GREEN, f"{name} {d.score:.2f}"
        else:
            color, text = GREY, f"? {name} {d.score:.2f}"
            cv2.rectangle(img, (x1, y1), (x2, y2), GREY, 1)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = min(img.shape[0] - 4, y2 + th + 8)
        cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), (20, 20, 20), -1)
        cv2.putText(img, text, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def main() -> int:
    ap = argparse.ArgumentParser(description="IndoorGuard HDMI viewer with scores")
    ap.add_argument("--config", default="configs/scene.corridor.tidl.yaml")
    ap.add_argument("--source", default=None, help="webcam (default) | folder of jpgs | video file")
    ap.add_argument("--camera-index", type=int, default=None, help="override camera.index")
    ap.add_argument("--width", type=int, default=None, help="override camera.width")
    ap.add_argument("--height", type=int, default=None, help="override camera.height")
    ap.add_argument("--warmup", type=float, default=1.5, help="seconds of camera frames to drop")
    ap.add_argument("--show-below", type=float, default=0.15,
                    help="also draw (grey, not tracked) candidates down to this score")
    ap.add_argument("--log", default="hdmi_view_log.csv", help="CSV of all detections ('' = off)")
    ap.add_argument("--snap-dir", default="snapshots")
    ap.add_argument("--replay-fps", type=float, default=5.0)
    ap.add_argument("--no-window", action="store_true", help="headless test: no imshow")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = run)")
    ap.add_argument("--windowed", action="store_true", help="start not full screen")
    ap.add_argument("--http-port", type=int, default=0,
                    help="browser mode: serve the view on this port (e.g. 8090); no window")
    ap.add_argument("--jpeg-quality", type=int, default=80)
    args = ap.parse_args()

    def _stop(signum, frame):  # Ctrl+C, kill, or closed SSH session -> clean shutdown
        raise KeyboardInterrupt
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _stop)
    if args.http_port:
        args.no_window = True

    scene = load_scene(args.config)
    m = scene.model
    conf = m.conf
    detector = OnnxDetector(
        m.path, scene.class_names, imgsz=m.imgsz, conf=min(args.show_below, conf), iou=m.iou,
        providers=m.providers, postproc=m.postproc, artifacts=m.artifacts,
        debug_level=0,
    )
    tracker = IoUTracker()
    risk = RiskEngine(scene.risk, scene.class_names, scene.zone_polygon)
    source = open_frames(args, scene)
    print(f"scene   : {scene.name}  model: {m.path}  providers: {detector.providers}")
    print(f"conf    : {conf} (grey candidates shown down to {args.show_below})")

    log_file = writer = None
    if args.log:
        log_file = open(args.log, "w", newline="")
        writer = csv.writer(log_file)
        writer.writerow(["t_s", "frame", "fps", "level", "class", "score", "above_conf",
                         "x1", "y1", "x2", "y2"])

    shared = server = None
    if args.http_port:
        shared = Shared()
        server = start_http(shared, args.http_port)
        print(f"browser : open http://<board-ip>:{args.http_port}  (Ctrl+C to stop)")

    full = not args.windowed
    if not args.no_window:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        if full:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    bag_id = scene.class_names.index("bag") if "bag" in scene.class_names else -1
    t_start = last_print = time.monotonic()
    fps = 0.0
    frame_no = 0
    best_bag = 0.0
    shown_bag = None
    level = "clear"
    try:
        while True:
            t0 = time.monotonic()
            frame = source.read()
            if frame is None:
                if isinstance(source, Camera):
                    print("camera returned no frame; retrying")
                    time.sleep(0.05)
                    continue
                break
            frame_no += 1
            h, w = frame.shape[:2]
            all_dets = detector.detect(frame)
            dets = [d for d in all_dets if d.score >= conf]  # same input the app tracks
            tracker.update(dets, t0)
            confirmed = tracker.confirmed(scene.risk.min_hits)
            assessment = risk.evaluate(confirmed, t0, (w, h))
            level = assessment.level

            dt = time.monotonic() - t0
            inst = 1.0 / dt if dt > 1e-6 else 0.0
            fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst

            vis = draw_overlay(frame, confirmed, assessment, scene.zone_polygon,
                               scene.class_names, fps)
            draw_scores(vis, all_dets, scene.class_names, conf)

            for d in all_dets:
                if d.cls_id == bag_id:
                    best_bag = max(best_bag, float(d.score))
            if writer:
                t_rel = round(t0 - t_start, 3)
                for d in all_dets:
                    writer.writerow([t_rel, frame_no, round(fps, 1), level,
                                     scene.class_names[d.cls_id], round(float(d.score), 3),
                                     int(d.score >= conf)] + [int(v) for v in d.box])

            if shared is not None:
                ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality])
                if ok:
                    status = {
                        "level": level, "fps": round(fps, 1), "frame": frame_no,
                        "best_bag_2s": shown_bag,
                        "detections": [{"cls": scene.class_names[d.cls_id],
                                        "score": round(float(d.score), 3),
                                        "above": bool(d.score >= conf),
                                        "box": [int(v) for v in d.box]} for d in all_dets],
                    }
                    with shared.lock:
                        shared.jpeg = buf.tobytes()
                        shared.seq += 1
                        shared.status = status

            if t0 - last_print >= 2.0:
                shown_bag = round(best_bag, 3) if best_bag > 0 else None
                bag_txt = f"{best_bag:.2f}" if best_bag > 0 else "-"
                print(f"[{t0 - t_start:6.1f}s] fps {fps:4.1f}  level {level:8s}  "
                      f"dets {len(dets)}  best bag score (last 2 s) {bag_txt}", flush=True)
                best_bag = 0.0
                last_print = t0

            if not args.no_window:
                cv2.imshow(WINDOW, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("f"):
                    full = not full
                    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
                if key == ord("s"):
                    Path(args.snap_dir).mkdir(parents=True, exist_ok=True)
                    p = Path(args.snap_dir) / f"snap_{frame_no:06d}.jpg"
                    cv2.imwrite(str(p), vis)
                    print(f"saved {p}")
            if not isinstance(source, Camera) and not args.no_window or args.http_port:
                if not isinstance(source, Camera):  # pace file replays like a live feed
                    wait = 1.0 / max(source.fps, 0.1) - (time.monotonic() - t0)
                    if wait > 0:
                        time.sleep(wait)
            if args.max_frames and frame_no >= args.max_frames:
                if args.no_window:
                    Path(args.snap_dir).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(Path(args.snap_dir) / "last_frame.jpg"), vis)
                break
    except KeyboardInterrupt:
        pass
    finally:
        if shared is not None:
            shared.stop.set()
        if server is not None:
            server.shutdown()
        source.release()
        if log_file:
            log_file.close()
        if not args.no_window:
            cv2.destroyAllWindows()
    print(f"HDMI_VIEW_DONE frames={frame_no} last_fps={fps:.1f} log={args.log or 'off'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
