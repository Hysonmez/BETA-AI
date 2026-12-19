#!/usr/bin/env python3
"""Canli kamera uygulamasi: QR tespit (TIDL, C7x) + okuma (zbar), T3 Gemstone O1 + IMX477.

camera (IMX477 -> tiovxisp -> tiovxmultiscaler, NV12)
-> YOLOX-tiny-lite QR model on C7x (TIDL)
-> boxes matched to the previous frame; each QR decoded once with zbar, in a worker thread
-> red box + text on the frame, the same text on the terminal
-> JPEG in its own thread -> MJPEG over HTTP, watch at http://<board>:8080/
Screen: yellow target hit area (25 % in left/right, 10 % top/bottom), red lock box + QR text,
FPS top left, ms clock top right.

Run as root: sudo bash src/baslat.sh (sources /opt/t3-edgeai-env, TIDL needs root).
"""
import argparse
import queue
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from qr_model import Detector, crop_for_decode, decode, pyzbar, to_image_boxes

RED = (0, 0, 255)
GREEN = (0, 255, 0)
YELLOW = (0, 220, 255)      # BGR: target hit area
WHITE = (255, 255, 255)
TARGET_MARGIN_X = 0.25      # target hit area: 25 % of the width off each side
TARGET_MARGIN_Y = 0.10      # and 10 % of the height off top and bottom
JPEG_QUALITY = 80
MATCH_IOU = 0.3             # same QR in consecutive frames if boxes overlap this much
RETRY_S = 0.15              # unread QR: try decoding again after this long
TRACK_TTL_S = 0.5           # forget a QR not seen for this long
DECODE_WORKERS = 2

# QR text may hold Turkish letters (ş ğ ı İ ö ü ç); cv2.putText draws ASCII only, so the
# label uses OpenCV's FreeType module (in the board's OpenCV) with DejaVu Sans.
LABEL_FONT_FILE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
LABEL_HEIGHT = 22                   # px
LABEL_FONT = cv2.freetype.createFreeType2()
LABEL_FONT.loadFontData(LABEL_FONT_FILE, 0)

# ---------- timing ----------
class Perf:
    """Mean ms per stage over a window; printed with --perf so we see where a frame's time goes."""
    def __init__(self):
        self.sum, self.n, self.t = {}, 0, time.perf_counter()

    def start(self):
        self.t = time.perf_counter()

    def lap(self, name):
        now = time.perf_counter()
        self.sum[name] = self.sum.get(name, 0.0) + (now - self.t) * 1000
        self.t = now

    def frame_done(self):
        self.n += 1

    def report(self):
        if not self.n:
            return ""
        parts = [f"{k} {v / self.n:.1f}" for k, v in self.sum.items()]
        total = sum(self.sum.values()) / self.n
        self.sum, self.n = {}, 0
        return f"[perf ms/kare] {'  '.join(parts)}  | toplam {total:.1f}"


def _lap(perf, name):
    if perf:
        perf.lap(name)


# ---------- camera ----------
def camera_pipeline(sensor, width, height):
    """Ask camera-isp-sdk for its ISP pipeline, cut the sink, end in appsink (NV12)."""
    cmd = ["camera-isp-sdk", "pipeline", sensor, "--sink", "fake", "--scale", f"{width}x{height}"]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    args = shlex.split(out[out.index("gst-launch-1.0"):].replace("\\\n", " "))  # drop "\" line continuations
    args = [x for x in args[1:] if x not in ("-e", "-v")]
    if "fpsdisplaysink" not in args:
        sys.exit(f"unexpected pipeline output:\n{out}")
    head = " ".join(args[:args.index("fpsdisplaysink")]).rstrip(" !")
    return head + " ! appsink name=sink max-buffers=1 drop=true sync=false emit-signals=false"


class Camera:
    def __init__(self, pipeline, perf=None):
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        self.Gst, self.perf = Gst, perf
        self.pipe = Gst.parse_launch(pipeline)
        self.sink = self.pipe.get_by_name("sink")
        if self.pipe.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            sys.exit("camera pipeline failed to start (did you run `sudo camera-isp-sdk setup`?)")

    def read(self):
        sample = self.sink.emit("try-pull-sample", 2 * self.Gst.SECOND)
        if sample is None:
            return None
        caps = sample.get_caps().get_structure(0)
        w, h = caps.get_value("width"), caps.get_value("height")
        buf = sample.get_buffer()
        ok, info = buf.map(self.Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            nv12 = np.frombuffer(info.data, np.uint8)[: w * h * 3 // 2].reshape(h * 3 // 2, w)
            _lap(self.perf, "kamera_bekleme")
            bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
            _lap(self.perf, "nv12->bgr")
            return bgr
        finally:
            buf.unmap(info)

    def close(self):
        self.pipe.set_state(self.Gst.State.NULL)


# ---------- detector with stage timing ----------
class TimedDetector(Detector):
    """Same as qr_model.Detector, but records preprocessing and model time for --perf."""
    def __call__(self, bgr, conf, perf=None):
        h, w = bgr.shape[:2]
        x, r = self.prepare(bgr)
        _lap(perf, "onisleme")
        dets = self.infer(x)
        _lap(perf, "model(C7x)")
        return to_image_boxes(dets, r, w, h, conf)


# ---------- tracking + background decoding ----------
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Track:
    def __init__(self, tid, box, score, now):
        self.id, self.box, self.score, self.seen = tid, box, score, now
        self.text, self.future, self.tried = "", None, 0.0


class QRTracker:
    """Keeps each QR across frames so it is decoded once, not on every frame.
    Decoding runs in a thread pool; the main loop never waits for it."""
    def __init__(self, decode_fn, workers=DECODE_WORKERS):
        self.decode = decode_fn
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.tracks, self.next_id = [], 1

    def update(self, frame, boxes, scores, now):
        """Returns tracks visible in this frame and (track, text) pairs that were just read."""
        newly_read = []
        for t in self.tracks:                       # collect finished decodes
            if t.future is not None and t.future.done():
                text = t.future.result()
                t.future = None
                if text and text != t.text:
                    t.text = text
                    newly_read.append(t)
        visible, free = [], list(self.tracks)
        for box, score in zip(boxes, scores):       # greedy IoU matching
            best = max(free, key=lambda t: iou(t.box, box), default=None)
            if best is not None and iou(best.box, box) >= MATCH_IOU:
                free.remove(best)
                best.box, best.score, best.seen = box, score, now
            else:
                best = Track(self.next_id, box, score, now)
                self.next_id += 1
                self.tracks.append(best)
            visible.append(best)
            if not best.text and best.future is None and now - best.tried >= RETRY_S:
                best.tried = now
                best.future = self.pool.submit(self.decode, crop_for_decode(frame, box))
        self.tracks = [t for t in self.tracks if now - t.seen <= TRACK_TTL_S or t.future is not None]
        return visible, newly_read

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def target_area(w, h):
    """Target hit area (x1, y1, x2, y2): 25 % in from left/right, 10 % in from top/bottom."""
    return (int(w * TARGET_MARGIN_X), int(h * TARGET_MARGIN_Y),
            int(w * (1 - TARGET_MARGIN_X)) - 1, int(h * (1 - TARGET_MARGIN_Y)) - 1)


def draw_scene(frame, t_capture):
    """Target hit area (yellow, no label) and a ms clock top right."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = target_area(w, h)
    cv2.rectangle(frame, (x1, y1), (x2, y2), YELLOW, 3)
    clock = time.strftime("%H:%M:%S", time.localtime(t_capture)) + f".{int(t_capture * 1000) % 1000:03d}"
    (tw, _), _ = cv2.getTextSize(clock, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.putText(frame, clock, (w - tw - 14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2, cv2.LINE_AA)


def draw(frame, track):
    x1, y1, x2, y2 = track.box
    cv2.rectangle(frame, (x1, y1), (x2, y2), RED, 3)
    if not track.text:                  # lock box only; text appears once the QR is read
        return
    label = track.text
    (tw, th), _ = LABEL_FONT.getTextSize(label, LABEL_HEIGHT, -1)
    ty = y1 - 8 if y1 - th - 12 > 0 else y2 + th + 8
    cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 6, ty + 4), RED, -1)
    LABEL_FONT.putText(frame, label, (x1 + 3, ty), LABEL_HEIGHT, WHITE, -1, cv2.LINE_AA, True)


# ---------- browser view ----------
class Latest:
    """Newest JPEG for the HTTP clients."""
    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg, self.seq = None, 0

    def put(self, jpeg):
        with self.cond:
            self.jpeg, self.seq = jpeg, self.seq + 1
            self.cond.notify_all()


class JpegWorker(threading.Thread):
    """Encodes the newest frame only; older frames are dropped if encoding falls behind."""
    def __init__(self, latest):
        super().__init__(daemon=True)
        self.latest, self.slot = latest, queue.Queue(maxsize=1)

    def submit(self, frame):
        try:
            self.slot.get_nowait()                  # drop the stale frame
        except queue.Empty:
            pass
        self.slot.put_nowait(frame)

    def run(self):
        while True:
            frame = self.slot.get()
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                self.latest.put(jpg.tobytes())


PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>Gemstone QR</title>
<style>body{background:#111;color:#eee;font-family:sans-serif;text-align:center}img{max-width:98vw}</style>
</head><body><h3>Gemstone O1 - QR tespit + okuma</h3><img src="/stream"></body></html>"""


def make_handler(latest):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path != "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(PAGE)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            seen = -1
            try:
                while True:
                    with latest.cond:
                        latest.cond.wait_for(lambda: latest.seq != seen, timeout=5)
                        jpeg, seen = latest.jpeg, latest.seq
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
    return Handler


# ---------- main ----------
def run_image(a, det):
    frame = cv2.imread(a.image)
    if frame is None:
        sys.exit(f"cannot read {a.image}")
    boxes, scores = det(frame, a.conf)
    draw_scene(frame, time.time())
    for i, (b, s) in enumerate(zip(boxes, scores)):
        t = Track(i + 1, b, s, 0.0)
        t.text = decode(crop_for_decode(frame, b))
        print(f"QR skor={s:.2f} kutu={b.tolist()} icerik={t.text!r}", flush=True)
        draw(frame, t)
    out = str(Path(a.image).with_suffix("")) + "_qr.jpg"
    cv2.imwrite(out, frame)
    print("yazildi:", out)


def run_camera(a, det):
    pipeline = a.pipeline or camera_pipeline(a.sensor, *a.size)
    print("pipeline:", pipeline, flush=True)
    print(f"cozucu: {'zbar' if pyzbar is not None else 'yok'}", flush=True)
    perf = Perf() if a.perf else None
    cam = Camera(pipeline, perf)
    latest = Latest()
    jpeg = JpegWorker(latest)
    jpeg.start()
    server = ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(latest))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"tarayicida ac: http://192.168.7.2:{a.port}/", flush=True)

    tracker = QRTracker(decode)
    n, t0, fps, last_perf = 0, time.time(), 0.0, time.time()
    try:
        while True:
            if perf:
                perf.start()
            frame = cam.read()
            t_capture = time.time()     # clock on the frame = when it reached the app
            if frame is None:
                print("kamera kare vermedi (2 s)", flush=True)
                continue
            boxes, scores = det(frame, a.conf, perf)
            now = time.time()
            visible, newly_read = tracker.update(frame, boxes, scores, now)
            _lap(perf, "takip+cozme_gonder")
            for tr in newly_read:
                print(f"[{time.strftime('%H:%M:%S')}] QR#{tr.id} okundu: {tr.text}  "
                      f"(skor {tr.score:.2f}, kutu {tr.box.tolist()})", flush=True)
            draw_scene(frame, t_capture)
            for tr in visible:
                draw(frame, tr)
            n += 1
            if now - t0 >= 1.0:
                fps, n, t0 = n / (now - t0), 0, now
            cv2.putText(frame, f"{fps:.1f} FPS", (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, GREEN, 2, cv2.LINE_AA)
            _lap(perf, "cizim")
            jpeg.submit(frame)
            if perf:
                perf.frame_done()
                if now - last_perf >= 5.0:
                    print(perf.report() + f"  | {fps:.1f} FPS  QR {len(visible)}", flush=True)
                    last_perf = now
    except KeyboardInterrupt:
        pass
    finally:
        tracker.close()
        cam.close()
        server.shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    models = Path(__file__).resolve().parent.parent / "model"
    p.add_argument("--model", default=models / "model.onnx")
    p.add_argument("--artifacts", default=models / "artifacts")
    p.add_argument("--sensor", default="imx477")
    p.add_argument("--size", nargs=2, type=int, default=(1280, 720), metavar=("W", "H"),
                   help="camera frame size after the hardware scaler (default 1280x720)")
    p.add_argument("--pipeline", help="full GStreamer pipeline ending in 'appsink name=sink' (overrides --sensor)")
    p.add_argument("--image", help="test on one image file instead of the camera; writes <image>_qr.jpg")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--cpu", action="store_true", help="no TIDL (PC test)")
    p.add_argument("--perf", action="store_true", help="print per-stage timing every 5 s")
    a = p.parse_args()

    det = TimedDetector(a.model, a.artifacts, a.cpu)
    if pyzbar is None:
        print("UYARI: pyzbar kurulu degil, QR icerigi okunmayacak (sadece tespit). Kurulum:\n"
              "  sudo apt install -y python3-pyzbar libzbar0", flush=True)
    (run_image if a.image else run_camera)(a, det)


if __name__ == "__main__":
    main()
