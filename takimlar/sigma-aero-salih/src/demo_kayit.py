#!/usr/bin/env python3
"""
T3-GEM-O1 (AM67A / J722S) C7x NPU basliksiz (headless) demo kayit ve MJPEG canli yayin betigi.
- cv2.imshow kullanmaz (monitorsuz calisma).
- /dev/video2 (CAP_V4L2) uzerinden kare okur, degerlendir.py ile birebir ayni on/son islemeyi uygular.
- TIDLExecutionProvider uzerinde v4 (8-bit) modelini calistirir ve NPU alt grafiklerini dogrular.
- 640x240 yan yana (Ham Giris | v4 8-bit NPU) goruntuyu MP4 olarak kaydeder ve 0.0.0.0:8080 MJPEG yayinlar.
- SIGINT / SIGTERM geldiginde VideoWriter ve kamerayi guvenle kapatarak MP4 dosyasini bozmadan sonlanir.
"""

from __future__ import annotations

import argparse
import glob
import os
import signal
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import onnxruntime as ort

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class StopFlag:
    """Sinyal isleyiciden kilitsiz (signal-safe) durdurma bayragi."""

    def __init__(self) -> None:
        self._stopped = False

    def set(self) -> None:
        self._stopped = True

    def is_set(self) -> bool:
        return self._stopped


class FrameBuffer:
    """Thread-safe latest JPEG frame holder for MJPEG HTTP clients."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq: int = 0
        self._closed: bool = False

    def update(self, jpeg_bytes: bytes) -> None:
        with self._cond:
            self._jpeg = jpeg_bytes
            self._seq += 1
            self._cond.notify_all()

    def get_latest(self) -> bytes | None:
        with self._cond:
            return self._jpeg

    def wait_next(self, last_seq: int, timeout: float = 0.25) -> tuple[bytes | None, int]:
        with self._cond:
            if not self._closed and self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            if self._closed:
                return None, self._seq
            return self._jpeg, self._seq

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


INDEX_HTML = b"""<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>T3-GEM-O1 NPU Canli Demo - v4 8-bit</title>
  <style>
    body {
      margin: 0;
      padding: 16px;
      background: #111;
      color: #eee;
      font-family: system-ui, -apple-system, sans-serif;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 12px;
    }
    h1 { font-size: 18px; margin: 0; font-weight: 600; }
    .meta { font-size: 13px; color: #aaa; }
    img {
      width: 100%;
      max-width: 1280px;
      height: auto;
      border: 1px solid #333;
      border-radius: 6px;
      background: #000;
    }
    a { color: #7cc4ff; }
  </style>
</head>
<body>
  <h1>T3-GEM-O1 C7x NPU Canli Demo &mdash; v4 (8-bit)</h1>
  <div class="meta">Sol: Ham Giris | Sag: v4 8-bit NPU &bull; <a href="/stream">Ham MJPEG</a> &bull; <a href="/snapshot.jpg">Anlik Kare</a></div>
  <img src="/stream" alt="Canli MJPEG Yayini" />
</body>
</html>
"""


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_handler(frame_buf: FrameBuffer, stop_event: threading.Event):
    class MJPEGHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(INDEX_HTML)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(INDEX_HTML)
                return

            if path == "/snapshot.jpg":
                jpg = frame_buf.get_latest()
                if jpg is None:
                    self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "Henuz kare yok")
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path == "/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.end_headers()

                last_seq = -1
                try:
                    while not stop_event.is_set():
                        jpg, seq = frame_buf.wait_next(last_seq, timeout=0.25)
                        if jpg is None:
                            if stop_event.is_set():
                                break
                            continue
                        if seq == last_seq:
                            continue
                        last_seq = seq
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(header)
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Bulunamadi")

    return MJPEGHandler


def build_tidl_session(model_path: str, artifacts_dir: str) -> ort.InferenceSession:
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model dosyasi bulunamadi: {model_path}")
    if not os.path.isdir(artifacts_dir):
        raise FileNotFoundError(f"TIDL artifacts klasoru bulunamadi: {artifacts_dir}")

    subgraphs = sorted(glob.glob(os.path.join(artifacts_dir, "subgraph_*_tidl_net.bin")))
    if not subgraphs:
        raise RuntimeError(f"TIDL subgraph_*.bin dosyalari bulunamadi: {artifacts_dir}")

    available = ort.get_available_providers()
    if "TIDLExecutionProvider" not in available:
        raise RuntimeError(f"TIDLExecutionProvider mevcut degil! Mevcut saglayicilar: {available}")

    providers = [
        (
            "TIDLExecutionProvider",
            {
                "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
                "artifacts_folder": artifacts_dir,
            },
        ),
        "CPUExecutionProvider",
    ]
    print(f"[NPU] Model: {model_path}", flush=True)
    print(f"[NPU] Artifacts: {artifacts_dir} ({len(subgraphs)} subgraph: {[os.path.basename(s) for s in subgraphs]})", flush=True)

    t0 = time.perf_counter()
    sess = ort.InferenceSession(model_path, providers=providers)
    load_s = time.perf_counter() - t0
    active_providers = sess.get_providers()
    if "TIDLExecutionProvider" not in active_providers:
        raise RuntimeError(f"TIDLExecutionProvider oturumda etkinlestirilemedi! Aktif: {active_providers}")

    print(f"[NPU] Oturum hazir ({load_s:.2f}s) | Aktif saglayicilar: {active_providers}", flush=True)
    return sess


class CameraGrabber:
    """Kameradan en guncel kareyi arka planda okuyup NPU ile paralel calistirir."""

    def __init__(self, cap: cv2.VideoCapture, stop_event: threading.Event) -> None:
        self._cap = cap
        self._stop_event = stop_event
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq: int = 0
        self._closed: bool = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        # Kameranin ilk karelerinde AE/AWB otururken baslangic tamponunu bosalt
        for _ in range(3):
            if self._stop_event.is_set() or self._closed:
                break
            self._cap.read()

        while not self._stop_event.is_set() and not self._closed:
            ret, frame = self._cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def get_frame(self, last_seq: int, timeout: float = 0.25) -> tuple[np.ndarray | None, int]:
        with self._cond:
            if not self._closed and not self._stop_event.is_set() and self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            if self._closed or self._stop_event.is_set() or self._seq == last_seq:
                return None, self._seq
            return self._frame, self._seq

    def stop(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._thread.join(timeout=2.0)
        self._cap.release()


def open_camera(device: str, width: int, height: int, cam_fps: int, fourcc: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Kamera acilamadi: {device} (CAP_V4L2)")

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if cam_fps > 0:
        cap.set(cv2.CAP_PROP_FPS, cam_fps)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    actual_buf = cap.get(cv2.CAP_PROP_BUFFERSIZE)
    fc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    actual_fc = "".join(chr((fc_int >> (8 * i)) & 0xFF) for i in range(4))
    print(
        f"[CAM] {device} acildi (CAP_V4L2) | {actual_w}x{actual_h} @ {actual_fps:.1f} fps | "
        f"FOURCC={actual_fc} | BUFFERSIZE={actual_buf:.0f}",
        flush=True,
    )
    return cap


def draw_label(frame: np.ndarray, text: str, x: int, y: int, scale: float = 0.45) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x0 = max(0, x - 4)
    y0 = max(0, y - th - 4)
    x1 = min(frame.shape[1] - 1, x + tw + 4)
    y1 = min(frame.shape[0] - 1, y + baseline + 3)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def preprocess_bgr(bgr: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """degerlendir.py ile birebir ayni on isleme: BGR->RGB, float32 [0,1], NCHW (1,3,H,W)."""
    if bgr.shape[1] != width or bgr.shape[0] != height:
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=np.float32)
    return bgr, inp


def postprocess_to_bgr(out: np.ndarray) -> np.ndarray:
    """degerlendir.py ile birebir ayni son isleme: clip [0,1] -> uint8 RGB->BGR."""
    pred_rgb = np.clip(np.transpose(out[0], (1, 2, 0)), 0.0, 1.0)
    return cv2.cvtColor((pred_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


def main() -> int:
    parser = argparse.ArgumentParser(description="T3-GEM-O1 NPU basliksiz demo kayit ve MJPEG yayin")
    parser.add_argument("--model", default=os.path.join(BASE_DIR, "model", "curve_denoise_v4_240x320.onnx"))
    parser.add_argument("--artifacts", default=os.path.join(BASE_DIR, "model", "artifacts_v4"))
    parser.add_argument("--device", default="/dev/video2")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--cam-fps", type=int, default=30, help="Kameradan istenen FPS (dusuk gecikme icin 30)")
    parser.add_argument("--fourcc", default="YUYV", help="V4L2 piksel formati (or. YUYV, MJPG veya bos)")
    parser.add_argument("--video-fps", type=float, default=20.0, help="Kaydedilen MP4 VideoWriter FPS degeri")
    parser.add_argument("--output", default=os.path.join(BASE_DIR, "demo_npu.mp4"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080, help="MJPEG HTTP portu (0 ise yayin kapali)")
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--max-frames", type=int, default=0, help=">0 ise bu kadar kare sonra dur (test modu)")
    parser.add_argument("--warmup", type=int, default=2, help="NPU isinma kare sayisi")
    parser.add_argument("--pid-file", default="/tmp/demo_kayit.pid")
    parser.add_argument("--verbose-frames", action="store_true", help="Her karede parlaklik/renk/hiz istatistigi yaz")
    args = parser.parse_args()

    pid = os.getpid()
    if args.pid_file:
        with open(args.pid_file, "w", encoding="utf-8") as f:
            f.write(f"{pid}\n")
    print(f"[SYS] demo_kayit.py baslatildi | PID={pid}", flush=True)

    stop_event = StopFlag()
    frame_buf = FrameBuffer()

    def handle_signal(signum, _frame) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    sess = build_tidl_session(args.model, args.artifacts)
    input_name = sess.get_inputs()[0].name

    dummy = np.zeros((1, 3, args.height, args.width), dtype=np.float32)
    for i in range(args.warmup):
        t_w0 = time.perf_counter()
        sess.run(None, {input_name: dummy})
        print(f"[NPU] Isinma {i + 1}/{args.warmup}: {(time.perf_counter() - t_w0) * 1000.0:.2f} ms", flush=True)

    cap = open_camera(args.device, args.width, args.height, args.cam_fps, args.fourcc)

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    fourcc_mp4 = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc_mp4, args.video_fps, (args.width * 2, args.height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"VideoWriter acilamadi: {args.output} (mp4v, {args.width * 2}x{args.height})")
    print(f"[REC] Kayit hedefi: {args.output} ({args.width * 2}x{args.height} @ {args.video_fps:.1f} FPS, mp4v)", flush=True)

    server = None
    server_thread = None
    if args.port > 0:
        handler_cls = make_handler(frame_buf, stop_event)
        server = ReusableThreadingHTTPServer((args.host, args.port), handler_cls)
        server_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.25}, daemon=True)
        server_thread.start()
        print(f"[HTTP] MJPEG canli yayin aktif: http://{args.host}:{args.port}/ (stream: /stream)", flush=True)

    grabber = CameraGrabber(cap, stop_event)
    grabber.start()

    frame_count = 0
    infer_times_ms: list[float] = []
    fps_smooth = 0.0
    t_start: float | None = None
    elapsed_total = 0.0
    last_log_t = time.perf_counter()
    last_cam_seq = 0
    jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality]

    try:
        while not stop_event.is_set():
            if args.max_frames > 0 and frame_count >= args.max_frames:
                break

            frame, cam_seq = grabber.get_frame(last_cam_seq, timeout=0.25)
            if frame is None:
                continue
            last_cam_seq = cam_seq
            if t_start is None:
                t_start = time.perf_counter()
                last_log_t = t_start

            raw_bgr, inp = preprocess_bgr(frame, args.width, args.height)

            t0 = time.perf_counter()
            out = sess.run(None, {input_name: inp})[0]
            infer_ms = (time.perf_counter() - t0) * 1000.0

            enh_bgr = postprocess_to_bgr(out)

            inst_fps = 1000.0 / infer_ms if infer_ms > 0 else 0.0
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)
            infer_times_ms.append(infer_ms)
            frame_count += 1

            if args.verbose_frames:
                raw_mean = raw_bgr.mean(axis=(0, 1))
                enh_mean = enh_bgr.mean(axis=(0, 1))
                print(
                    f"[KARE {frame_count:03d}] NPU={infer_ms:5.2f} ms ({inst_fps:5.2f} FPS) | "
                    f"Ham BGR ort=({raw_mean[0]:5.1f},{raw_mean[1]:5.1f},{raw_mean[2]:5.1f}) [L={raw_bgr.mean():5.1f}] -> "
                    f"NPU BGR ort=({enh_mean[0]:5.1f},{enh_mean[1]:5.1f},{enh_mean[2]:5.1f}) [L={enh_bgr.mean():5.1f}]",
                    flush=True,
                )

            combined = np.hstack([raw_bgr, enh_bgr])
            cv2.line(combined, (args.width, 0), (args.width, args.height - 1), (80, 80, 80), 1)
            draw_label(combined, "Ham Giris", 8, 18, scale=0.48)
            draw_label(combined, "v4 8-bit NPU", args.width + 8, 18, scale=0.48)
            draw_label(combined, f"{fps_smooth:.1f} FPS | {infer_ms:.1f} ms", args.width + 8, 38, scale=0.45)

            writer.write(combined)

            if server is not None:
                ok, enc = cv2.imencode(".jpg", combined, jpeg_params)
                if ok:
                    frame_buf.update(enc.tobytes())

            now = time.perf_counter()
            if not args.verbose_frames and (now - last_log_t) >= 5.0:
                elapsed = now - t_start
                wall_fps = frame_count / elapsed if elapsed > 0 else 0.0
                avg_ms = float(np.mean(infer_times_ms[-50:]))
                print(
                    f"[DURUM] {frame_count} kare | NPU ort={avg_ms:.2f} ms ({1000.0 / avg_ms:.2f} FPS) | "
                    f"Kayit hizi={wall_fps:.2f} FPS | Sure={elapsed:.1f}s",
                    flush=True,
                )
                last_log_t = now
    finally:
        if t_start is not None:
            elapsed_total = time.perf_counter() - t_start
        frame_buf.close()
        grabber.stop()
        writer.release()
        if server is not None:
            server.shutdown()
            server.server_close()
        if server_thread is not None:
            server_thread.join(timeout=2.0)

        size_bytes = os.path.getsize(args.output) if os.path.exists(args.output) else 0
        if infer_times_ms:
            mean_ms = float(np.mean(infer_times_ms))
            npu_fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
        else:
            mean_ms, npu_fps = 0.0, 0.0
        wall_fps = frame_count / elapsed_total if elapsed_total > 0 else 0.0

        try:
            if os.path.exists(args.output):
                os.chmod(args.output, 0o644)
                sudo_uid = os.environ.get("SUDO_UID")
                sudo_gid = os.environ.get("SUDO_GID")
                if sudo_uid and sudo_gid:
                    os.chown(args.output, int(sudo_uid), int(sudo_gid))
        except OSError:
            pass

        if args.pid_file and os.path.exists(args.pid_file):
            try:
                with open(args.pid_file, "r", encoding="utf-8") as f:
                    if f.read().strip() == str(pid):
                        os.remove(args.pid_file)
            except OSError:
                pass

        print(
            f"[SON] Temiz kapatildi | Kare={frame_count} | Sure={elapsed_total:.2f}s | "
            f"NPU ort={mean_ms:.2f} ms ({npu_fps:.2f} FPS) | Dongu={wall_fps:.2f} FPS | "
            f"Dosya={args.output} ({size_bytes} bayt)",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
