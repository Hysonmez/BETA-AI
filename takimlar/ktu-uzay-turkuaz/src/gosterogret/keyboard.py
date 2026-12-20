"""Operator keys from the USB keyboard on the board and from the terminal (SSH).

The USB keyboard is read through /dev/input (root), so it works whatever the console shows and may be
plugged in at any time. It is grabbed, so the keys do not also type into the login console behind the
picture. Keys are matched by position: T, R, H ... are the same on the Turkish Q and US layouts.
"""

from __future__ import annotations

import fcntl
import glob
import os
import select
import struct
import sys
import termios
import time
import tty

# Linux key code -> command
CODES = {57: "teach", 20: "teach", 28: "finish", 96: "finish", 33: "finish", 19: "reset",
         103: "more", 30: "more", 78: "more", 108: "less", 44: "less", 74: "less",
         35: "heat", 37: "camera", 50: "mode", 1: "quit", 16: "quit"}
CHARS = {" ": "teach", "t": "teach", "\n": "finish", "\r": "finish", "f": "finish", "r": "reset",
         "\x1b[A": "more", "a": "more", "+": "more", "\x1b[B": "less", "z": "less", "-": "less",
         "h": "heat", "k": "camera", "m": "mode", "\x1b": "quit", "q": "quit"}
_NEEDED = (1, 20, 57)               # Esc, T, Space: tells a keyboard from media keys and power buttons
_CTRL, _C = (29, 97), 46
_EVENT = struct.Struct("llHHi")     # struct input_event
_EV_KEY, _KEY_BYTES = 1, 96


def _ior(nr, size):
    return (2 << 30) | (size << 16) | (ord("E") << 8) | nr


_GRAB = (1 << 30) | (4 << 16) | (ord("E") << 8) | 0x90


def _bit(bits, n):
    return bool(bits[n // 8] >> (n % 8) & 1)


def decode(data, ctrl=False):
    """Raw input events -> ([commands], ctrl held). Only presses count, not auto-repeat."""
    out = []
    for _, _, kind, code, value in _EVENT.iter_unpack(data[:len(data) // _EVENT.size * _EVENT.size]):
        if kind != _EV_KEY:
            continue
        if code in _CTRL:
            ctrl = value != 0
        elif value == 1:
            if ctrl and code == _C:
                out.append("interrupt")
            elif not ctrl and code in CODES:
                out.append(CODES[code])
    return out, ctrl


def decode_text(text):
    """Terminal input -> [commands]; arrow keys arrive as "Esc [ A"."""
    out, i = [], 0
    while i < len(text):
        n = 3 if text.startswith("\x1b[", i) else 1
        key = text[i:i + n]
        out.append(CHARS.get(key if n == 3 else key.lower(), ""))
        i += n
    return [c for c in out if c]


class Keyboard:
    def __init__(self):
        self._devices = {}          # path -> [fd, grabbed]
        self._ctrl = False
        self._queue = []
        self._scanned = -1e9
        self._saved = None
        try:
            fd = sys.stdin.fileno()
            if os.isatty(fd) and os.tcgetpgrp(fd) == os.getpgrp():
                self._saved = termios.tcgetattr(fd)
                tty.setcbreak(fd)
        except (OSError, ValueError, termios.error):
            pass

    @property
    def connected(self):
        """True when a USB keyboard is in use."""
        return bool(self._devices)

    def _scan(self):
        for path in glob.glob("/dev/input/event*"):
            if path in self._devices:
                continue
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
            except OSError:         # not root
                continue
            bits = bytearray(_KEY_BYTES)
            try:
                fcntl.ioctl(fd, _ior(0x20 + _EV_KEY, _KEY_BYTES), bits)
            except OSError:
                pass
            if all(_bit(bits, k) for k in _NEEDED):
                self._devices[path] = [fd, False]
            else:
                os.close(fd)

    def _read_device(self, path):
        dev = self._devices[path]
        try:
            if not dev[1]:
                down = bytearray(_KEY_BYTES)
                fcntl.ioctl(dev[0], _ior(0x18, _KEY_BYTES), down)
                if any(down):       # e.g. the Enter that started the program: let the console see its release
                    return
                fcntl.ioctl(dev[0], _GRAB, 1)
                dev[1] = True
                while select.select([dev[0]], [], [], 0)[0]:    # typed before the grab
                    os.read(dev[0], _EVENT.size * 64)
                return
            while select.select([dev[0]], [], [], 0)[0]:
                commands, self._ctrl = decode(os.read(dev[0], _EVENT.size * 64), self._ctrl)
                self._queue += commands
        except OSError:             # unplugged
            os.close(dev[0])
            del self._devices[path]

    def poll(self):
        """Next command or ""."""
        if time.monotonic() - self._scanned > 2:
            self._scanned = time.monotonic()
            self._scan()
        for path in list(self._devices):
            self._read_device(path)
        if self._saved is not None and select.select([sys.stdin], [], [], 0)[0]:
            self._queue += decode_text(os.read(sys.stdin.fileno(), 64).decode("ascii", "ignore"))
        return self._queue.pop(0) if self._queue else ""

    def clear(self):
        """Forgets keys pressed while the program was busy."""
        while self.poll():
            pass

    def close(self):
        for fd, _ in self._devices.values():
            os.close(fd)            # also ends the grab
        self._devices = {}
        if self._saved is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._saved)
            self._saved = None
