"""Frame sources. One capture thread owns the device, keeps only the newest frame and reconnects.

States: opening -> streaming -> lost (no new frame for LOST_AFTER_S) -> reopening with backoff
0.5/1/2 s (repeating 2 s). Readers get (frame, seq, t_capture_ns); seq increases by one per frame
captured, so a stale frame is never returned as new. ImageSource serves still images the same way.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from . import log

LOST_AFTER_S = 1.0
BACKOFF_S = (0.5, 1.0, 2.0)
WIDTH_PX, HEIGHT_PX, FPS = 1280, 720, 30


def gst_pipeline(device: str, w: int = WIDTH_PX, h: int = HEIGHT_PX, fps: int = FPS) -> str:
    # The queue puts decoding and color conversion on two A53 cores; in one thread 720p stays near 27 FPS.
    return (f"v4l2src device={device} io-mode=2 ! image/jpeg,width={w},height={h},framerate={fps}/1 ! "
            "jpegdec idct-method=ifast ! queue max-size-buffers=2 ! "
            "videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false")


@dataclass
class CameraInfo:
    backend: str = ""
    fourcc: str = ""
    width_px: int = 0
    height_px: int = 0
    fps: float = 0.0
    opens: int = 0
    read_errors: int = 0
    bad_shape: int = 0
    extra: Dict[str, str] = field(default_factory=dict)


class FrameSlot:
    """Single-slot newest-frame buffer shared by the capture thread and readers."""

    def __init__(self):
        self._cond = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self.seq = 0
        self.t_capture_ns = 0

    def put(self, frame: np.ndarray) -> None:
        with self._cond:
            self._frame, self.seq, self.t_capture_ns = frame, self.seq + 1, time.monotonic_ns()
            self._cond.notify_all()

    def get(self, after_seq: int, timeout_s: float) -> Tuple[Optional[np.ndarray], int, int]:
        with self._cond:
            self._cond.wait_for(lambda: self.seq > after_seq, timeout=timeout_s)
            if self.seq > after_seq:
                return self._frame, self.seq, self.t_capture_ns
            return None, after_seq, 0


def _fourcc(code: float) -> str:
    c = int(code)
    return "".join(chr((c >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")


def open_capture(device: str, backend: str, info: CameraInfo):
    """Open the device; returns a cv2.VideoCapture or None. Records what the driver accepted."""
    import cv2

    cap = None
    if backend in ("auto", "gst"):
        cap = cv2.VideoCapture(gst_pipeline(device), cv2.CAP_GSTREAMER)
        if cap.isOpened():
            info.backend = "gstreamer"
        else:
            cap = None
    if cap is None and backend in ("auto", "v4l2", "any"):
        api = cv2.CAP_V4L2 if backend != "any" else cv2.CAP_ANY
        target = int(device) if device.isdigit() else device
        cap = cv2.VideoCapture(target, api)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH_PX)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT_PX)
        cap.set(cv2.CAP_PROP_FPS, FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            return None
        info.backend = "v4l2" if backend != "any" else "any"
    info.fourcc = _fourcc(cap.get(cv2.CAP_PROP_FOURCC)) if info.backend != "gstreamer" else "MJPG"
    info.width_px = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    info.height_px = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    info.fps = float(cap.get(cv2.CAP_PROP_FPS))
    info.opens += 1
    return cap


class Camera:
    """USB UVC camera with an owning capture thread and automatic reconnect."""

    def __init__(self, device: str, backend: str = "auto", on_open: Optional[Callable[[str], object]] = None):
        """on_open(device) runs in its own thread after the first frame of every open (focus lock)."""
        self.device, self.backend, self.on_open = device, backend, on_open
        self.info = CameraInfo()
        self.slot = FrameSlot()
        self.state = "opening"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            cap = open_capture(self.device, self.backend, self.info)
            if cap is None:
                self.state = "reopening"
                delay = BACKOFF_S[min(attempt, len(BACKOFF_S) - 1)]
                log.warn("camera", "open_failed", device=self.device, attempt=attempt + 1, retry_s=delay)
                attempt += 1
                self._stop.wait(delay)
                continue
            log.info("camera", "opened", device=self.device, backend=self.info.backend, fourcc=self.info.fourcc,
                     width=self.info.width_px, height=self.info.height_px, fps=self.info.fps)
            attempt, hook = 0, self.on_open
            last_ok = time.monotonic()
            try:
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    now = time.monotonic()
                    if ok and frame is not None and frame.shape == (HEIGHT_PX, WIDTH_PX, 3):
                        self.state = "streaming"
                        last_ok = now
                        self.slot.put(frame)
                        if hook is not None:
                            threading.Thread(target=hook, args=(self.device,), name="camera-lock", daemon=True).start()
                            hook = None
                        continue
                    if ok:
                        self.info.bad_shape += 1
                    else:
                        self.info.read_errors += 1
                    if now - last_ok > LOST_AFTER_S:
                        self.state = "lost"
                        log.warn("camera", "lost", device=self.device, since_s=round(now - last_ok, 2))
                        break
                    time.sleep(0.01)
            finally:
                cap.release()

    def latest(self, after_seq: int, timeout_s: float = LOST_AFTER_S):
        return self.slot.get(after_seq, timeout_s)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def list_images(path: Path) -> List[Path]:
    """A single image file or the images directly inside a folder (sorted by name)."""
    path = Path(path)
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_SUFFIXES else []
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    return []


class ImageSource:
    """Camera-less live source: a file or folder of still images, plus images pushed over HTTP.

    Each image is offered as a fresh frame every `period_s` (so the live loop, counter and viewer run
    exactly as with a camera). A folder is re-scanned after each pass, so images copied from the PC
    (scp) appear without a restart. An uploaded image (`push`, browser upload) replaces the folder and
    is repeated until the next upload. States: streaming, waiting (nothing to show yet).
    """

    def __init__(self, path: Optional[Path], period_s: float = 1.0):
        if period_s <= 0:
            raise ValueError("period_s must be > 0")
        self.path = Path(path) if path is not None else None
        self.period_s = period_s
        self.info = CameraInfo()
        self.info.backend = "images"
        self.state = "waiting"
        self.current: Optional[Path] = None
        self._files: List[Path] = []
        self._i = 0
        self._pushed: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._seq = 0
        self._next_t = 0.0

    def push(self, frame: np.ndarray, name: str = "upload") -> None:
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError(f"expected HxWx3 uint8 image, got {frame.shape} {frame.dtype}")
        with self._lock:
            self._pushed = frame
            self.current = Path(name)
            self._next_t = 0.0

    def _next_file_frame(self) -> Optional[np.ndarray]:
        import cv2

        if self.path is None:
            return None
        if self._i >= len(self._files):
            self._files, self._i = list_images(self.path), 0
        while self._i < len(self._files):
            p = self._files[self._i]
            self._i += 1
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is not None:
                self.current = p
                return im
            self.info.read_errors += 1
            log.warn("camera", "image_unreadable", path=p.name)
        return None

    def latest(self, after_seq: int, timeout_s: float = LOST_AFTER_S):
        wait = self._next_t - time.monotonic()
        if wait > 0:
            time.sleep(min(wait, timeout_s))
            if time.monotonic() < self._next_t:
                return None, after_seq, 0
        with self._lock:
            frame = self._pushed
        if frame is None:
            frame = self._next_file_frame()
        if frame is None:
            self.state = "waiting"
            time.sleep(min(self.period_s, timeout_s))
            return None, after_seq, 0
        self.state = "streaming"
        self._seq = max(self._seq, after_seq) + 1
        self._next_t = time.monotonic() + self.period_s
        return frame, self._seq, time.monotonic_ns()

    def close(self) -> None:
        pass
