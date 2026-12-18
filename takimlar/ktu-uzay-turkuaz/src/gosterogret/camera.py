"""Camera wrapper. Also reads a video file or a folder of images (testing without a camera).

V4L2 cameras are read on a background thread that keeps only the newest frame, so MJPEG decoding
(~50 ms for 1280x720 on the A53) overlaps with the network instead of adding to every loop.

lock_exposure() fixes exposure, gain, white balance and focus. On the Logitech BRIO the auto
modes do not report their current values (exposure_time_absolute / focus_absolute read back
the defaults), so simply switching them off gives a dark, out-of-focus image. Instead the
auto-exposure brightness is measured, then manual exposure/gain are searched to match it, and
focus is swept for the sharpest centre region.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np


class Camera:
    def __init__(self, source=0, width=1280, height=720, fps=30):
        self.source = source
        self._files = None
        self.device = None
        self._thread = None
        self._frame = None
        if isinstance(source, str) and Path(source).is_dir():
            self._files = sorted(glob.glob(os.path.join(source, "**", "*.jpg"), recursive=True)
                                 + glob.glob(os.path.join(source, "**", "*.png"), recursive=True))
            if not self._files:
                raise RuntimeError(f"no images in {source}")
            self._i = 0
            return
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        self.device = f"/dev/video{source}" if isinstance(source, int) else source
        self.cap = cv2.VideoCapture(source, cv2.CAP_V4L2 if isinstance(source, int) else cv2.CAP_ANY)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {source}")
        if isinstance(source, int):
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._lock = threading.Condition()
            self._seq, self._err, self._last = 0, None, 0
            self._running = True
            self._thread = threading.Thread(target=self._reader, daemon=True)
            self._thread.start()

    # -- frames -------------------------------------------------------------------------
    def _reader(self):
        fails = 0
        while self._running:
            ok, frame = self.cap.read()
            with self._lock:
                if ok:
                    self._frame, self._seq, self._err, fails = frame, self._seq + 1, None, 0
                else:
                    fails += 1
                    if fails >= 30:
                        self._err = "camera read failed"
                self._lock.notify_all()
            if not ok:
                time.sleep(0.05)

    @property
    def size(self):
        if self._files is not None:
            return cv2.imread(self._files[0]).shape[1::-1]
        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read(self, timeout=2.0):
        """Returns the newest frame that has not been returned before."""
        if self._files is not None:
            img = cv2.imread(self._files[self._i % len(self._files)])
            self._i += 1
            self._frame = img
            time.sleep(0.03)
            return img
        if self._thread is None:                      # video file
            ok, frame = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError("video read failed")
            self._frame = frame
            return frame
        with self._lock:
            if not self._lock.wait_for(lambda: self._seq > self._last or self._err, timeout):
                raise RuntimeError("no new camera frame within timeout")
            if self._err and self._seq <= self._last:
                raise RuntimeError(self._err)
            self._last = self._seq
            return self._frame

    def latest(self):
        """Newest frame without waiting or marking it as read (for a preview); None before the first."""
        return self._frame

    def _fresh(self, n=3):
        """Skips n frames (a control change needs a few frames to take effect), returns the next."""
        for _ in range(n):
            self.read()
        return self.read()

    # -- controls -----------------------------------------------------------------------
    def _v4l2(self, *args):
        return subprocess.run([shutil.which("v4l2-ctl"), "-d", str(self.device), *args],
                              capture_output=True, text=True)

    def _controls(self):
        out = self._v4l2("--list-ctrls").stdout
        return {line.split()[0] for line in out.splitlines() if line.strip()}

    def _set(self, **kw):
        r = self._v4l2("-c", ",".join(f"{k}={v}" for k, v in kw.items()))
        return r.returncode == 0

    @staticmethod
    def _centre(img, fraction=0.5):
        h, w = img.shape[:2]
        s = int(min(h, w) * fraction)
        return cv2.cvtColor(img[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2], cv2.COLOR_BGR2GRAY)

    def _brightness(self, n=3):
        return float(np.mean([self._centre(self._fresh(n), 0.8).mean()]))

    def _sharpness(self):
        g = self._centre(self._fresh(3), 0.5)
        return float(cv2.Laplacian(g, cv2.CV_64F).var())

    def lock_exposure(self, settle_frames=30, powerline_hz=50, max_exposure=400) -> str:
        """Fixes exposure, gain, white balance and focus at what the auto modes chose. Returns a report.

        Locking matters: if brightness or focus changes between teaching and inspection everything
        looks defective."""
        if self._files is not None or self._thread is None or not shutil.which("v4l2-ctl"):
            return "not a V4L2 camera (or v4l2-ctl missing), nothing to lock"
        t0 = time.time()
        ctrls = self._controls()
        report = []
        if "power_line_frequency" in ctrls:      # Turkey: 50 Hz mains; 60 Hz setting flickers under LED/fluorescent light
            self._set(power_line_frequency=1 if powerline_hz == 50 else 2)
            report.append(f"powerline {powerline_hz} Hz")
        # 1) let the auto modes settle, remember their brightness
        auto = {}
        for name, value in (("auto_exposure", 3), ("white_balance_automatic", 1), ("focus_automatic_continuous", 1)):
            if name in ctrls:
                auto[name] = value
        if auto:
            self._set(**auto)
        for _ in range(settle_frames):
            self.read()
        target = self._brightness(5)
        # 2) white balance: the BRIO reports its auto temperature, so freezing it keeps the colour
        if "white_balance_automatic" in ctrls:
            self._set(white_balance_automatic=0)
            wb = self._v4l2("--get-ctrl=white_balance_temperature").stdout.strip()
            report.append(f"WB locked ({wb.split(':')[-1].strip()} K)" if wb else "WB locked")
        # 3) focus: sweep for the sharpest centre (auto focus position is not readable)
        if "focus_automatic_continuous" in ctrls and "focus_absolute" in ctrls:
            self._set(focus_automatic_continuous=0)
            best = max(((self._set(focus_absolute=f) and self._sharpness()) or 0.0, f) for f in range(0, 256, 25))
            lo, hi = max(0, best[1] - 20), min(255, best[1] + 20)
            best = max(best, *(((self._set(focus_absolute=f) and self._sharpness()) or 0.0, f)
                               for f in range(lo, hi + 1, 5)))
            self._set(focus_absolute=best[1])
            report.append(f"focus {best[1]} (sharpness {best[0]:.0f})")
        # 4) exposure (then gain) to match the auto brightness
        if "auto_exposure" in ctrls and "exposure_time_absolute" in ctrls:
            self._set(auto_exposure=1, exposure_dynamic_framerate=0) if "exposure_dynamic_framerate" in ctrls \
                else self._set(auto_exposure=1)
            gain = 0
            if "gain" in ctrls:
                self._set(gain=0)
            lo, hi = np.log(3), np.log(max_exposure)
            for _ in range(9):                                  # bisection in log exposure
                e = int(round(np.exp((lo + hi) / 2)))
                self._set(exposure_time_absolute=e)
                if self._brightness() < target:
                    lo = np.log(e)
                else:
                    hi = np.log(e)
            exposure = int(round(np.exp(hi)))
            self._set(exposure_time_absolute=exposure)
            if "gain" in ctrls and self._brightness() < 0.9 * target:
                glo, ghi = 0, 255
                while ghi - glo > 4:
                    g = (glo + ghi) // 2
                    self._set(gain=g)
                    if self._brightness() < target:
                        glo = g
                    else:
                        ghi = g
                gain = ghi
                self._set(gain=gain)
            final = self._brightness(5)
            report.append(f"exposure {exposure} (x100 us), gain {gain}, brightness {final:.0f} (auto {target:.0f})")
        report.append(f"{time.time() - t0:.1f} s")
        return "; ".join(report)

    def list_controls(self) -> str:
        if not shutil.which("v4l2-ctl") or self.device is None:
            return "v4l2-ctl not available"
        return self._v4l2("--list-ctrls").stdout

    def release(self):
        if self._files is not None:
            return
        if self._thread is not None:
            self._running = False
            self._thread.join(timeout=2)
        self.cap.release()
