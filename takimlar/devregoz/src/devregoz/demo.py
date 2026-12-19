"""Live application: frame source -> Detector -> counts/board -> overlay -> local MJPEG viewer.

Two sources share the same loop, model and viewer:
    bash scripts/demo.sh --kamera /dev/v4l/by-id/<id>-video-index0    # USB camera
    bash scripts/demo.sh --kaynak goruntu --goruntu ~/gorseller [--goruntu-aralik-s 1]  # still images
In image mode a folder (re-scanned, so files copied from the PC with scp appear) and/or images uploaded
from the browser page (POST /goruntu) are processed; the counter uses each image on its own (window 0 s).

States: init -> warmup -> ready -> running <-> camera_lost -> stopping.
Exit codes: 0 clean stop, 2 usage, 3 model/runtime, 6 camera never delivered a frame (camera mode only).
"""
from __future__ import annotations

import argparse
import functools
import signal
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from . import kit, log, manifest, metrics, postprocess, preprocess, stream, usage

# BGR, one per class; the page gets the same colors through /siniflar.
COLORS = [(0, 184, 255), (255, 140, 20), (110, 235, 0), (255, 60, 230), (70, 35, 255), (255, 230, 0),
          (0, 105, 255), (175, 85, 255), (255, 255, 255), (255, 70, 90), (255, 195, 120), (255, 120, 180),
          (0, 255, 190), (40, 240, 255)]  # BGR, vivid: they must read on a green board and on the black page
LABELS = {"entegre": "Entegre", "usb_a": "USB-A", "usb_b": "USB-B", "usb_c": "USB-C", "usb_micro": "Micro USB",
          "ethernet": "Ethernet", "pin_header": "Pin header", "buton": "Buton",
          "dc_jak": "DC jak", "hdmi": "HDMI", "ses_jaki": "Ses jakı", "anahtar": "Anahtar",
          "sogutucu": "Soğutucu", "jumper": "Jumper"}
PLAIN = str.maketrans("ğı", "gi")  # the OpenCV font has no Turkish letters
BOARD_LABELS = {"zybo": "Zybo Z7-20", "nucleo": "NUCLEO-H753ZI", "o1": "T3 Gemstone O1", "uno": "Arduino Uno"}
TEAM_ROOT = Path(__file__).resolve().parents[2]
WARMUP_RUNS = 20
FIRST_FRAME_TIMEOUT_S = 10.0
SLOW_WINDOW_S = 10.0
SLOW_FPS = 10.0
VIEW_THREADS = 2  # drawing and JPEG take about 40 ms a frame on one A53 core
VIEW_ASPECT = 1  # the page shows only the centre square the model sees; a smaller JPEG is also faster


def class_info(classes: List[str]) -> List[dict]:
    """Name, Turkish label and CSS color of every class for the page."""
    out = []
    for i, c in enumerate(classes):
        b, g, r = COLORS[i % len(COLORS)]
        out.append({"ad": c, "etiket": LABELS.get(c, c), "renk": f"#{r:02x}{g:02x}{b:02x}"})
    return out


@functools.lru_cache(maxsize=256)
def badge(text: str, color: tuple, k: float) -> np.ndarray:
    """Color dot and white text on near black; rendered once, then only blended into each frame."""
    import cv2

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, k, 1)
    b = np.full((th + 14, tw + 2 * th + 8, 3), 18, np.uint8)
    cv2.circle(b, (4 + th // 2, len(b) // 2), max(3, th // 3), color, -1, cv2.LINE_AA)
    cv2.putText(b, text, (4 + int(1.5 * th), th + 5), font, k, (245, 245, 245), 1, cv2.LINE_AA)
    return b


def draw(img: np.ndarray, dets: np.ndarray, classes: List[str], rows: Optional[List[dict]] = None,
         header: str = "", scores: bool = True) -> np.ndarray:
    """Boxes with dark translucent labels. A label that would cover an earlier one is left out (box color = class).

    rows/header add the count list for still images; the live page shows it in its own panel.
    """
    import cv2

    font, k = cv2.FONT_HERSHEY_SIMPLEX, max(0.5, img.shape[1] / 1280 * 0.6)
    placed: List[tuple] = []
    for x1, y1, x2, y2, s, c in dets:
        col = COLORS[int(c) % len(COLORS)]
        x, y = int(x1), int(y1)
        cv2.rectangle(img, (x, y), (int(x2), int(y2)), col, 2)
        b = badge(f"{classes[int(c)]} {s:.2f}" if scores else classes[int(c)], col, k)
        h, w = b.shape[:2]
        x, top = max(0, min(x, img.shape[1] - w)), max(0, y - h)
        if any(x < r and x + w > lx and top < bt and top + h > t for lx, t, r, bt in placed):
            continue
        placed.append((x, top, x + w, top + h))
        area = img[top:top + h, x:x + w]
        if area.shape == b.shape:
            area[:] = np.maximum(area >> 2, b)  # dark glass: the picture stays faintly visible
    lines = [header] if header else []
    lines += [f"{r['sinif']:<11}{r['bulunan']:>2}" + ("" if r["beklenen"] is None else
              f"/{r['beklenen']:<2} {r['durum']}") for r in rows or []]
    for i, line in enumerate(lines):
        cv2.putText(img, line, (10, 24 + 24 * i), font, 0.6, (255, 255, 255), 2)
    return img


def draw_area(img: np.ndarray, size_px: int) -> np.ndarray:
    """Outline the centre square the model sees and black out the rest, where nothing is ever detected."""
    import cv2

    g = preprocess.geometry(img.shape[1], img.shape[0], size_px)
    x1, y1 = g.x0_px + g.side_px, g.y0_px + g.side_px
    for part in (img[:g.y0_px], img[y1:], img[g.y0_px:y1, :g.x0_px], img[g.y0_px:y1, x1:]):
        part[:] = 0
    cv2.rectangle(img, (g.x0_px + 3, g.y0_px + 3), (x1 - 4, y1 - 4), (24, 252, 83), 4)
    return img


def no_camera_frame(width_px: int, text: str = "KAMERA YOK") -> np.ndarray:
    import cv2

    h = width_px * 9 // 16
    img = np.zeros((h, width_px, 3), np.uint8)
    cv2.putText(img, text, (width_px // 8, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
    return img


def encode(img: np.ndarray, width_px: int, quality: int = 80) -> bytes:
    import cv2

    h = int(img.shape[0] * width_px / img.shape[1])
    if img.shape[1] != width_px:
        img = cv2.resize(img, (width_px, h))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


class Viewer:
    """Publishes every camera frame with the latest boxes, so the picture never waits for the detector."""

    def __init__(self, hub: stream.Hub, m: manifest.Manifest, width_px: int):
        self.hub, self.m, self.width_px = hub, m, width_px
        self.names = [LABELS.get(c, c).translate(PLAIN) for c in m.classes]
        self.latest = (np.zeros((0, 6)), None)  # (dets, status) swapped as one object by the detector loop
        self.dt, self.t_last = 0.05, time.monotonic()
        self.lock, self.taken, self.shown = threading.Lock(), 0, 0

    def show(self, frame: np.ndarray, seq: int = 0) -> None:
        dets, status = self.latest
        if status is None:
            return
        t0 = time.perf_counter_ns()
        x0 = max(0, (frame.shape[1] - round(frame.shape[0] * VIEW_ASPECT)) // 2)  # fewer pixels, faster JPEG
        shifted = dets - np.array([x0, 0, x0, 0, 0, 0], dets.dtype)
        vis = draw_area(frame[:, x0:frame.shape[1] - x0].copy(), self.m.input_size_px)
        vis = draw(vis, shifted, self.names, scores=False)
        jpeg = encode(vis, self.width_px)
        draw_ms = (time.perf_counter_ns() - t0) / 1e6
        with self.lock:
            if seq < self.shown:
                return  # the other thread already published a newer frame
            self.shown, now = seq, time.monotonic()
            self.dt, self.t_last = 0.95 * self.dt + 0.05 * (now - self.t_last), now  # mean gap, bursts
            self.hub.publish(jpeg, {**status, "jpeg_bytes": len(jpeg), "goruntu_fps": round(1 / max(self.dt, 1e-3), 1),
                                    "tespit_yasi_ms": round((time.monotonic_ns() - status["t_capture_ns"]) / 1e6),
                                    "gecikme_ms": {**status["gecikme_ms"], "draw": round(draw_ms, 2)}})

    def run(self, cam, stop: threading.Event) -> None:
        """Runs in VIEW_THREADS threads; each takes the newest frame that no other thread has taken."""
        try:
            while not stop.is_set():
                frame, seq, _ = cam.latest(self.taken)
                with self.lock:
                    if frame is None or seq <= self.taken:
                        continue
                    self.taken = seq
                self.show(frame, seq)
        except Exception as e:  # a dead viewer must not look like a frozen camera
            log.error("demo", "viewer_failed", reason=e)
            stop.set()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="devregoz.demo")
    ap.add_argument("--kaynak", choices=("kamera", "goruntu"), default="kamera")
    ap.add_argument("--kamera", help="/dev/v4l/by-id/...-video-index0 (kaynak kamera)")
    ap.add_argument("--goruntu", type=Path, help="image file or folder (kaynak goruntu; optional with uploads)")
    ap.add_argument("--goruntu-aralik-s", type=float, default=1.0, help="seconds per image (kaynak goruntu)")
    ap.add_argument("--manifest", type=Path, default=TEAM_ROOT / "model" / "manifest.json")
    ap.add_argument("--beklenen", type=Path, default=TEAM_ROOT / "model" / "beklenen.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--akis-genislik", type=int, default=720)
    ap.add_argument("--mod", choices=("tidl", "cpu"), default="tidl")
    ap.add_argument("--log-seviye", choices=sorted(log.LEVELS), default="INFO")
    a = ap.parse_args(argv)
    if a.kaynak == "kamera" and not a.kamera:
        ap.error("--kaynak kamera needs --kamera")
    if a.kaynak == "goruntu" and a.goruntu_aralik_s <= 0:
        ap.error("--goruntu-aralik-s must be > 0")
    image_mode = a.kaynak == "goruntu"
    log.setup(a.log_seviye)
    try:
        m = manifest.load(a.manifest)
        if a.beklenen.exists():
            profiles = kit.load_profiles(a.beklenen, m.classes)
        else:
            profiles = {}
            log.warn("demo", "no_profiles", path=a.beklenen, mode="count_only")
        counter = kit.LiveCounter(m.classes, profiles, window_s=0.0 if image_mode else kit.WINDOW_S)
    except (manifest.ManifestError, kit.ProfileError) as e:
        log.error("demo", "config_invalid", reason=e)
        return 2
    from . import camera_ctrl
    from .camera import Camera, ImageSource
    from .detector import Detector
    from .runtime import InferenceError

    try:
        det = Detector(m, a.mod)
        warm = np.zeros((720, 1280, 3), np.uint8)
        for _ in range(WARMUP_RUNS):
            det(warm, m.live_conf)
    except InferenceError as e:
        log.error("demo", "runtime_failed", reason=e)
        return 3
    hub = stream.Hub(class_info(m.classes))
    if image_mode:
        cam = ImageSource(a.goruntu, a.goruntu_aralik_s)

        def on_image(data: bytes):
            import cv2

            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("not a decodable JPEG/PNG")
            cam.push(img)
            log.info("demo", "image_uploaded", width=img.shape[1], height=img.shape[0], bytes=len(data))
            return img.shape[1], img.shape[0]

        hub.on_image = on_image
        source_name = str(a.goruntu) if a.goruntu else "upload"
    else:
        cam = Camera(a.kamera, on_open=camera_ctrl.relock)
        source_name = a.kamera
    srv = stream.serve(hub, a.host, a.port)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    log.info("demo", "ready", source=a.kaynak, url=f"http://{a.host}:{a.port}/",
             provider="TIDL" if det.runtime.tidl_active else "CPU")
    use = usage.Usage()
    viewer = Viewer(hub, m, a.akis_genislik)
    if not image_mode:
        for _ in range(VIEW_THREADS):
            threading.Thread(target=viewer.run, args=(cam, stop), daemon=True).start()
    seq, processed, boxed, skipped, fps, t_last = 0, 0, 0, 0, 0.0, time.monotonic()
    started, got_frame, rc = time.monotonic(), False, 0
    win_start, win_count = time.monotonic(), 0
    try:
        while not stop.is_set():
            frame, new_seq, t_cap = cam.latest(seq)
            if frame is None:
                counter.reset()
                text = "GORUNTU BEKLENIYOR" if image_mode else "KAMERA YOK"
                hub.publish(encode(no_camera_frame(a.akis_genislik, text), a.akis_genislik),
                            {"kaynak": a.kaynak, "kamera": cam.state, "seq": seq, "kart": None, "sayim": []})
                if not image_mode and not got_frame and time.monotonic() - started > FIRST_FRAME_TIMEOUT_S:
                    log.error("demo", "no_first_frame", device=source_name)
                    rc = 6
                    break
                continue
            got_frame = True
            skipped += max(0, new_seq - seq - 1)
            seq = new_seq
            r = det(frame, m.live_conf)
            r.dets = postprocess.one_label_per_part(r.dets, m.nms_iou)
            med = counter.update(metrics.counts(r.dets, m.num_classes, m.live_conf))
            board = counter.board and {"ad": counter.board, "etiket": BOARD_LABELS.get(counter.board, counter.board),
                                       "eslesme": round(counter.score, 3)}
            near = counter.best[1] and {"etiket": BOARD_LABELS.get(counter.best[1], counter.best[1]),
                                        "eslesme": round(counter.best[0], 3)}
            processed += 1
            boxed += bool(len(r.dets) and (r.dets[:, 4] >= m.live_conf).any())
            win_count += 1
            now = time.monotonic()
            if not image_mode and now - win_start >= SLOW_WINDOW_S:
                win_fps = win_count / (now - win_start)
                if win_fps < SLOW_FPS:
                    log.warn("demo", "slow", fps=round(win_fps, 2), window_s=SLOW_WINDOW_S)
                win_start, win_count = now, 0
            fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6)
            t_last = now
            viewer.latest = (r.dets, {
                "kaynak": a.kaynak, "goruntu": getattr(cam, "current", None) and cam.current.name,
                "kamera": cam.state, "seq": seq, "t_capture_ns": t_cap, "t_publish_ns": time.monotonic_ns(),
                "islenen_kare": processed, "kutulu_kare": boxed, "atlanan_kare": skipped,
                "saglayici": "TIDL" if det.runtime.tidl_active else "CPU", "fps": round(fps, 2),
                "gecikme_ms": {k: round(v, 2) for k, v in r.ms.items()}, "kart": board,
                "en_yakin": near, "kullanim": use.read(), "sayim": counter.rows(med)})
            if image_mode:
                viewer.show(frame)
    finally:
        log.info("demo", "stopping", processed=processed, skipped=skipped)
        cam.close()
        srv.shutdown()
        srv.server_close()
        det.close()
        log.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
