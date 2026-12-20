"""Full-screen pictures on the HDMI monitor without a desktop, and the heat map blending.

Talks to the kernel display driver (DRM/KMS) directly: no extra package. The picture is scaled straight
into a buffer of the screen's size (the display hardware's own scaler is not used). A background thread
draws the pictures, so the camera stays fluid on screen although the inspection runs at ~5 FPS.
The monitor can be plugged in or out at any time; problems here never stop the inspection.
"""

from __future__ import annotations

import ctypes
import fcntl
import glob
import mmap
import os
import struct
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import overlay

# tried in this order (next_mode() moves on); lower pixel clocks first, they are easier on the cable
MODES = ((1366, 768), (1920, 1080), (1024, 768), (1600, 900), (1280, 720))
_INTERLACED = 1 << 4
OFF_S = 1.0             # signal pause before a new mode; without it the monitor often reports "no signal"
_XR24 = struct.unpack("<I", b"XR24")[0]         # B, G, R, unused bytes: OpenCV's BGRA order


def connected_output(root="/sys/class/drm"):
    """(device name, connector id) of the first connected output, or None."""
    for status in sorted(glob.glob(f"{root}/card*-*/status")):
        if Path(status).read_text().strip() == "connected":
            d = Path(status).parent
            return d.name.split("-")[0], int((d / "connector_id").read_text())
    return None


def pick_mode(modes, want=None, choice=0):
    """modes: [(width, height, refresh, flags)]. Returns an index: size `want`, else entry number `choice`
    (wrapping around) of those in MODES that the monitor offers; progressive, nearest to 60 Hz."""
    offered = {m[:2] for m in modes if not m[3] & _INTERLACED}
    sizes = [s for s in ((want,) if want else MODES) if s in offered]
    if not sizes:
        raise RuntimeError(f"the monitor does not offer {'%dx%d' % want if want else 'a usable mode'}")
    size = sizes[choice % len(sizes)]
    return min((i for i, m in enumerate(modes) if m[:2] == size and not m[3] & _INTERLACED),
               key=lambda i: abs(modes[i][2] - 60))


def place(picture, screen, margin=0.0):
    """(x, y, w, h) of the whole picture centred on the screen; `margin`: fraction kept black per side."""
    s = min(screen[0] / picture[0], screen[1] / picture[1]) * (1 - 2 * margin)
    w, h = int(round(picture[0] * s)), int(round(picture[1] * s))
    return (screen[0] - w) // 2, (screen[1] - h) // 2, w, h


class KmsOutput:
    """One connected monitor. write() takes BGR pictures, or None for black."""

    def __init__(self, output, margin=0.0, want=None, choice=0):
        card, self._connector = output
        self._margin, self._maps, self._buffers, self._turn = margin, [], [], 0
        self._area = [None, None]       # where the last picture is in each buffer
        self._fd = os.open(f"/dev/dri/{card}", os.O_RDWR | os.O_CLOEXEC)
        try:
            ids = (ctypes.c_uint32 * 16)()
            res = self._ioctl(0xA0, "=4Q8I", 0, ctypes.addressof(ids), 0, 0, 0, 16, 0, 0, 0, 0, 0, 0)
            if not res[5]:
                raise RuntimeError("no display controller")
            self._crtc = ids[0]
            mode = self._best_mode(want, choice)
            self.size = struct.unpack_from("=H", mode, 4)[0], struct.unpack_from("=H", mode, 14)[0]
            self._buffers = [self._framebuffer(*self.size) for _ in range(2)]
            self._ioctl(0xA2, "=Q7I68s", 0, 0, self._crtc, 0, 0, 0, 0, 0, b"")           # output off
            time.sleep(OFF_S)
            con = ctypes.c_uint32(self._connector)
            self._ioctl(0xA2, "=Q7I68s", ctypes.addressof(con), 1, self._crtc, self._buffers[0][0], 0, 0, 0, 1, mode)
            planes = (ctypes.c_uint32 * 16)()           # without the universal-planes cap: overlays only
            if not self._ioctl(0xB5, "=QII", ctypes.addressof(planes), 16, 0)[1]:
                raise RuntimeError("no overlay plane")
            self._plane = planes[0]
        except BaseException:
            self.close()
            raise

    def _ioctl(self, nr, fmt, *values):
        buf = bytearray(struct.pack(fmt, *values))
        fcntl.ioctl(self._fd, (3 << 30) | (len(buf) << 16) | (0x64 << 8) | nr, buf)
        return struct.unpack(fmt, buf)

    def _best_mode(self, want, choice):
        """Asking with count 0 makes the kernel read the monitor again: after boot it knows only a short list."""
        con = "=4Q12I"
        n = self._ioctl(0xA7, con, *[0] * 8, self._connector, *[0] * 7)[4]
        raw = ctypes.create_string_buffer(68 * max(n, 1))
        n = min(n, self._ioctl(0xA7, con, 0, ctypes.addressof(raw), 0, 0, n, 0, 0, 0, self._connector, *[0] * 7)[4])
        modes = []
        for i in range(n):
            f = struct.unpack_from("=I10HIII", raw, 68 * i)
            modes.append((f[1], f[6], f[11], f[12]))
        i = pick_mode(modes, want, choice)
        return raw.raw[68 * i:68 * (i + 1)]

    def _framebuffer(self, w, h):
        """Returns (framebuffer id, writable (h, w, 4) array); the memory starts black."""
        _, _, _, _, handle, pitch, size = self._ioctl(0xB2, "=6IQ", h, w, 32, 0, 0, 0, 0)
        fb = self._ioctl(0xB8, "=5I12I4x4Q", 0, w, h, _XR24, 0, handle, 0, 0, 0, pitch, *[0] * 7, *[0] * 4)[0]
        offset = self._ioctl(0xB3, "=2IQ", handle, 0, 0)[2]
        mem = mmap.mmap(self._fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=offset)
        self._maps.append(mem)
        return fb, np.ndarray((h, w, 4), np.uint8, mem, strides=(pitch, 4, 1))

    def write(self, bgr):
        self._turn ^= 1                                 # draw into the buffer that is not on screen
        fb, pixels = self._buffers[self._turn]
        if bgr is not None and bgr.shape[1::-1] == self.size and not self._margin:
            cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA, dst=pixels)
            self._area[self._turn] = None
            self._show(fb)
            return
        x, y, pw, ph = place(bgr.shape[1::-1], self.size, self._margin) if bgr is not None else (0, 0, 0, 0)
        if self._area[self._turn] != (x, y, pw, ph):    # clear what an earlier picture left
            pixels[:] = 0
            self._area[self._turn] = (x, y, pw, ph)
        if bgr is not None:
            cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA), (pw, ph), dst=pixels[y:y + ph, x:x + pw])
        self._show(fb)

    def _show(self, fb):
        w, h = self.size
        self._ioctl(0xB7, "=4I2i2I4I", self._plane, self._crtc, fb, 0, 0, 0, w, h, 0, 0, h << 16, w << 16)

    def close(self):
        self._buffers = []
        for mem in self._maps:
            mem.close()
        self._maps = []
        os.close(self._fd)          # the kernel frees the framebuffers and switches the output off


class HeatBlend:
    """Blends the heat map of the inspected centred square into the whole camera frame."""

    def __init__(self):
        self._key, self._heat = None, None      # (heat * alpha, 255 - alpha), both uint8

    def draw(self, frame, side, result, threshold):
        """`side`: pixel size of the centred square that was inspected. Returns a new frame."""
        out = frame.copy()
        if result is None:
            return out
        h, w = frame.shape[:2]
        sw, sh = (side, side) if side else (w, h)
        if self._key is None or self._key[0] is not result or self._key[1:] != (sw, sh, threshold):
            self._key = (result, sw, sh, threshold)
            small = (max(sw // 4, 1), max(sh // 4, 1))              # the map is smooth: blend small, enlarge
            hm, a = overlay.heat(result.amap, small, threshold * 1.5 if threshold else float(result.amap.max()) or 1.0)
            alpha = cv2.cvtColor(cv2.convertScaleAbs(a, alpha=0.6), cv2.COLOR_GRAY2BGR)
            self._heat = (cv2.resize(cv2.multiply(hm, alpha, scale=1 / 255), (sw, sh)),
                          cv2.resize(255 - alpha, (sw, sh)))
        y, x = (h - sh) // 2, (w - sw) // 2
        part = out[y:y + sh, x:x + sw]
        part[:] = cv2.add(cv2.multiply(part, self._heat[1], scale=1 / 255), self._heat[0])
        return out


class Monitor:
    """picture((width, height)) -> BGR picture to show, best of that size, or None for a black screen."""

    def __init__(self, picture, fps=15, margin=0.0, want=None, output=KmsOutput, find=connected_output):
        self._picture, self._period, self._margin = picture, 1.0 / fps, margin
        self._output, self._find, self._want = output, find, want
        self._choice = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def next_mode(self):
        """Switches to the next resolution (wrapping around); forgets a fixed `want`."""
        self._choice, self._want = self._choice + 1, None

    def _run(self):
        # Linux nice values are per thread: the inspection goes first
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 5)
        said = None
        while not self._stop.is_set():
            out = None
            try:
                found = self._find()
                if found:
                    choice = self._choice
                    out = self._output(found, self._margin, self._want, choice)
                note = "%dx%d" % out.size if out else "no monitor connected (waiting)"
                if note != said:
                    print("monitor:", note, flush=True)
                    said = note
                checked = time.monotonic()
                while out and choice == self._choice and not self._stop.is_set():
                    t0 = time.monotonic()
                    out.write(self._picture(out.size))
                    if t0 - checked > 2:
                        checked = t0
                        if self._find() != found:
                            break
                    self._stop.wait(max(0.001, self._period - (time.monotonic() - t0)))
            except Exception as e:  # noqa: BLE001  the inspection must go on without a picture
                if str(e) != said:
                    print("monitor:", e, file=sys.stderr, flush=True)
                    said = str(e)
            finally:
                if out:
                    out.close()
            self._stop.wait(0.5)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=3)
