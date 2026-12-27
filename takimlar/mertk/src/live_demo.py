#!/usr/bin/env python3
"""
SigmaFOD-TileNPU — T3 Gemstone O1 Canli Demo Uygulamasi.
USB 3.0 1080p UVC Kamera + Cift-C7x Paralel Tiled NPU + Yerlesik ICM-20948 IMU Homografi
+ Kart Ustu GREEN/RED LED + Headless Linux Framebuffer (/dev/fb0) / HDMI HUD Ciktisi.
"""

from __future__ import annotations

import argparse
import http.server
import os
import socket
import socketserver
import threading
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from imu_homography import BoardLedController, ICM20948Reader, project_pixel_to_ground_cm
from tiled_infer import Detection, DualC7xTiledDetector


class _MjpegStreamServer:
    """Harici paket gerektirmeyen yerel ag MJPEG canli ekran yayini (MacBook/telefon tarayicisi icin)."""

    def __init__(self, port: int = 8080) -> None:
        self.port = port
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._jpeg: Optional[bytes] = None
        self._server: Optional[socketserver.ThreadingTCPServer] = None
        self._thread: Optional[threading.Thread] = None

    def update(self, frame_bgr: np.ndarray, quality: int = 78) -> None:
        h, w = frame_bgr.shape[:2]
        if w > 1280:
            scale = 1280.0 / w
            stream_img = cv2.resize(frame_bgr, (1280, int(h * scale)), interpolation=cv2.INTER_LINEAR)
        else:
            stream_img = frame_bgr
        ok, buf = cv2.imencode(".jpg", stream_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return
        with self._cond:
            self._jpeg = buf.tobytes()
            self._cond.notify_all()

    def start(self) -> None:
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path in ("/", "/index.html"):
                    html = (
                        "<!doctype html><html><head><meta charset='utf-8'>"
                        "<title>SigmaFOD-TileNPU Canli</title>"
                        "<style>html,body{margin:0;height:100%;background:#0b0e14;display:flex;"
                        "align-items:center;justify-content:center;overflow:hidden;}"
                        "img{max-width:100vw;max-height:100vh;object-fit:contain;}</style>"
                        "</head><body><img src='/stream.mjpg'></body></html>"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                elif self.path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                    self.end_headers()
                    try:
                        while True:
                            with parent._cond:
                                parent._cond.wait(timeout=1.0)
                                data = parent._jpeg
                            if not data:
                                continue
                            self.wfile.write(b"--FRAME\r\n")
                            self.send_header("Content-Type", "image/jpeg")
                            self.send_header("Content-Length", str(len(data)))
                            self.end_headers()
                            self.wfile.write(data)
                            self.wfile.write(b"\r\n")
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                else:
                    self.send_error(404)

        class ReusableTCPServer(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._server = ReusableTCPServer(("0.0.0.0", self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

        ip = "127.0.0.1"
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
        except OSError:
            pass
        print(f"[SigmaFOD-TileNPU] Canli MJPEG ekran yayini hazir -> http://{ip}:{self.port}")

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def load_class_names(model_dir: Path) -> List[str]:
    for cand in (model_dir.parent / "test-seti" / "siniflar.txt", model_dir / "siniflar.txt"):
        if cand.exists():
            return [l.strip() for l in cand.read_text(encoding="utf-8").splitlines() if l.strip()]
    return ["bolt_nut", "washer", "wire_metal", "clamp_tool", "plastic_debris", "stone_fod"]


def write_framebuffer(frame_bgr: np.ndarray, fb_path: str = "/dev/fb0") -> bool:
    """X11 gerektirmeyen T3 Gemstone OS Minimal imaji icin dogrudan HDMI /dev/fb0 yazimi."""
    try:
        vsize = Path("/sys/class/graphics/fb0/virtual_size").read_text().strip().split(",")
        fb_w, fb_h = int(vsize[0]), int(vsize[1])
        bpp = int(Path("/sys/class/graphics/fb0/bits_per_pixel").read_text().strip())
        resized = cv2.resize(frame_bgr, (fb_w, fb_h), interpolation=cv2.INTER_LINEAR)
        if bpp == 32:
            bgra = cv2.cvtColor(resized, cv2.COLOR_BGR2BGRA)
            raw = bgra.tobytes()
        elif bpp == 16:
            r = (resized[:, :, 2].astype(np.uint16) >> 3) << 11
            g = (resized[:, :, 1].astype(np.uint16) >> 2) << 5
            b = resized[:, :, 0].astype(np.uint16) >> 3
            raw = (r | g | b).tobytes()
        else:
            raw = resized.tobytes()
        with open(fb_path, "wb") as fb:
            fb.write(raw)
        return True
    except Exception:
        return False


def dedup_class_agnostic(
    dets: List[Detection], iou_thresh: float = 0.40, ios_thresh: float = 0.60
) -> List[Detection]:
    """Canli HUD icin siniftan bagimsiz tekil kutu filtresi (her fiziksel cisimde en yuksek skorlu tek kutu)."""
    if len(dets) <= 1:
        return dets
    ordered = sorted(dets, key=lambda d: d.score, reverse=True)
    kept: List[Detection] = []
    for cand in ordered:
        c_area = max(0.0, cand.x2 - cand.x1) * max(0.0, cand.y2 - cand.y1)
        duplicate = False
        for k in kept:
            xx1 = max(cand.x1, k.x1)
            yy1 = max(cand.y1, k.y1)
            xx2 = min(cand.x2, k.x2)
            yy2 = min(cand.y2, k.y2)
            inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
            if inter <= 0.0:
                continue
            k_area = max(0.0, k.x2 - k.x1) * max(0.0, k.y2 - k.y1)
            iou = inter / (c_area + k_area - inter + 1e-6)
            ios = inter / (min(c_area, k_area) + 1e-6)
            if iou >= iou_thresh or ios >= ios_thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def draw_hud(
    frame: np.ndarray,
    dets: List[Detection],
    classes: List[str],
    fps: float,
    infer_ms: float,
    cam_height_cm: float,
    pitch_deg: float,
    roll_deg: float,
    blur_risk: bool,
    imu_hw: bool,
) -> np.ndarray:
    h, w = frame.shape[:2]
    fod_count = len(dets)

    # Ust durum cubugu (2 satir: 720p/1080p tum cozunurluklerde sifir cakisma)
    banner_color = (20, 20, 180) if fod_count > 0 else (20, 130, 30)
    cv2.rectangle(frame, (0, 0), (w, 82), (15, 18, 24), -1)
    cv2.rectangle(frame, (0, 78), (w, 82), banner_color, -1)

    status_txt = f"FOD ALARM: {fod_count} CISIM" if fod_count > 0 else "PIST TEMIZ"
    cv2.putText(frame, f"SigmaFOD-TileNPU | {status_txt}", (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

    imu_tag = "ICM-20948" if imu_hw else "IMU-SIM"
    tele = f"Dual-C7x: {fps:4.1f} FPS ({infer_ms:4.1f} ms) | {imu_tag} P:{pitch_deg:+4.1f} R:{roll_deg:+4.1f}"
    cv2.putText(frame, tele, (14, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 235, 255), 2)

    if blur_risk:
        cv2.putText(frame, "UYARI: YUKSEK SARSINTI", (14, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (0, 215, 255), 2)

    # Tespit kutulari ve IMU homografi (X_cm, Y_cm) etiketleri
    for d in dets:
        x1, y1, x2, y2 = int(d.x1), int(d.y1), int(d.x2), int(d.y2)
        cls_name = classes[d.class_id] if 0 <= d.class_id < len(classes) else f"cls_{d.class_id}"
        ground = project_pixel_to_ground_cm(
            (d.x1 + d.x2) * 0.5, d.y2, w, h, cam_height_cm, pitch_deg, roll_deg
        )
        coord_str = f" ({ground[0]:+.0f}cm, {ground[1]:.0f}cm)" if ground else ""
        label = f"{cls_name} {d.score:.2f}{coord_str}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 60, 255), 3)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        ty = max(th + 8, y1 - 6)
        cv2.rectangle(frame, (x1, ty - th - 8), (x1 + tw + 8, ty + 2), (0, 40, 200), -1)
        cv2.putText(frame, label, (x1 + 4, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="SigmaFOD-TileNPU canli HDMI/LED demo")
    parser.add_argument("--model-dir", type=Path, default=Path("model"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--cam-height-cm", type=float, default=160.0)
    parser.add_argument("--mount-pitch-deg", type=float, default=45.0)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--provider", choices=["tidl", "cpu"], default="tidl")
    parser.add_argument("--output-mode", choices=["mjpeg", "fb0", "window", "none"], default="mjpeg")
    parser.add_argument("--port", type=int, default=8080, help="MJPEG canli ekran portu")
    args = parser.parse_args()

    onnx_candidates = sorted(args.model_dir.glob("*.onnx"))
    if not onnx_candidates:
        raise FileNotFoundError(f"model/ icinde .onnx bulunamadi: {args.model_dir}")

    classes = load_class_names(args.model_dir)
    detector = DualC7xTiledDetector(
        onnx_path=onnx_candidates[0],
        artifacts_dir=args.model_dir / "artifacts",
        provider=args.provider,
        conf_thresh=args.conf,
    )
    imu = ICM20948Reader(mount_pitch_offset_deg=args.mount_pitch_deg)
    leds = BoardLedController()

    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        raise RuntimeError(f"USB kamera acilamadi: /dev/video{args.camera}")

    mjpeg_srv: Optional[_MjpegStreamServer] = None
    if args.output_mode == "mjpeg":
        mjpeg_srv = _MjpegStreamServer(port=args.port)
        mjpeg_srv.start()

    ema_fps = 10.0
    print("[SigmaFOD-TileNPU] Canli akis basladi. Cikmak icin Ctrl+C.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            imu_state = imu.read()
            t0 = time.perf_counter()
            dets = dedup_class_agnostic(detector.detect_tiled(frame))
            infer_ms = (time.perf_counter() - t0) * 1000.0
            inst_fps = 1000.0 / max(infer_ms, 1e-3)
            ema_fps = 0.85 * ema_fps + 0.15 * inst_fps

            leds.set_fod_alarm(len(dets) > 0)
            hud = draw_hud(
                frame,
                dets,
                classes,
                ema_fps,
                infer_ms,
                args.cam_height_cm,
                imu_state.pitch_deg,
                imu_state.roll_deg,
                imu_state.motion_blur_risk,
                imu_state.hardware_active,
            )

            if args.output_mode == "mjpeg" and mjpeg_srv is not None:
                mjpeg_srv.update(hud)
            elif args.output_mode == "fb0":
                write_framebuffer(hud, "/dev/fb0")
            elif args.output_mode == "window":
                cv2.imshow("SigmaFOD-TileNPU", hud)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if mjpeg_srv is not None:
            mjpeg_srv.stop()
        leds.set_fod_alarm(False)
        cap.release()
        imu.close()
        detector.close()
        if args.output_mode == "window":
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
