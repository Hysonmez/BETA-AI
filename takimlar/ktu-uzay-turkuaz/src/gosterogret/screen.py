"""Operator interface on the HDMI monitor: inspected picture with heat map on the left; the verdict, one
bar and the keys that are useful right now on the right. Laid out on a 1920x1080 grid and scaled to the monitor's resolution."""

from __future__ import annotations

import time

import cv2
import numpy as np

from .monitor import HeatBlend

GRID = (1920, 1080)
FONTS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _rgb(hexa):
    return tuple(int(hexa[i:i + 2], 16) for i in (4, 2, 0))        # BGR


BG, CARD, LINE = _rgb("0E0E0E"), _rgb("1C1C1C"), _rgb("4A4A4A")
TEXT, MUTED, SOFT = _rgb("F2F2F2"), _rgb("9A9A9A"), _rgb("C8C8C8")
# the only colours: a strip and a frame that carry the verdict
COLORS = {"good": _rgb("4C8C5A"), "defect": _rgb("B23A3A"), "error": _rgb("B23A3A")}

VIEW = (40, 40, 1000)               # x, y, side of the picture
X, WIDTH = 1084, 796                # the right column
KEYS = {"teach": ("Boşluk", "Öğret"), "finish": ("Enter", "Bitir"), "more": ("↑ ↓", "Hassasiyet"),
        "reset": ("R", "Sıfırla"), "quit": ("Esc", "Çıkış")}


def tr(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


class Screen:
    """update(**info) from the main loop; draw(size) from the display thread -> BGR picture of that size."""

    def __init__(self, view):
        self._view = view                   # () -> newest inspected square (BGR) or None
        self._fonts = []
        for path in FONTS:
            f = cv2.freetype.createFreeType2()
            f.loadFontData(path, 0)
            self._fonts.append(f)
        self._heat = HeatBlend()
        self._info, self._drawn = {}, None
        self._canvas = None

    def update(self, **info):
        self._info = info                   # replaced as a whole: the display thread never sees half of it

    # -- drawing helpers in grid units ---------------------------------------------------
    def _p(self, x, y):
        return int(round(self._ox + x * self._s)), int(round(self._oy + y * self._s))

    def _box(self, x, y, w, h, color, r=16, border=None):
        if border is not None:
            self._box(x, y, w, h, border, r)
            self._box(x + 2, y + 2, w - 4, h - 4, color, r - 2)
            return
        (x0, y0), (x1, y1), img = self._p(x, y), self._p(x + w, y + h), self._canvas
        r = max(int(min(r * self._s, (x1 - x0) / 2, (y1 - y0) / 2)), 0)
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
        cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
        for cx in (x0 + r, x1 - r):
            for cy in (y0 + r, y1 - r):
                cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)

    def _size(self, text, size, bold):
        (w, _), _ = self._fonts[bold].getTextSize(text, max(int(size * self._s), 6), -1)
        return w / self._s

    def _text(self, text, x, y, size, color=TEXT, bold=False, align="l", width=None):
        """y is the baseline. Shrinks the text to `width`. Returns the x behind the text."""
        w = self._size(text, size, bold)
        if width and w > width:
            size *= width / w
            w = self._size(text, size, bold)
        x -= {"l": 0, "c": w / 2, "r": w}[align]
        self._fonts[bold].putText(self._canvas, text, self._p(x, y), max(int(size * self._s), 6), color, -1,
                                  cv2.LINE_AA, True)
        return x + w

    # -- parts ---------------------------------------------------------------------------
    def draw(self, size):
        info = self._info
        if self._canvas is None or self._canvas.shape[1::-1] != tuple(size):
            self._canvas, self._drawn = np.zeros((size[1], size[0], 3), np.uint8), None
            self._s = min(size[0] / GRID[0], size[1] / GRID[1])
            self._ox, self._oy = (size[0] - GRID[0] * self._s) / 2, (size[1] - GRID[1] * self._s) / 2
        if info is not self._drawn:
            self._drawn = info
            self._column(info)
        self._picture(info)
        return self._canvas

    def _picture(self, info):
        x, y, side = VIEW
        flash = time.monotonic() - info.get("taught_at", -9) < 0.35
        (x0, y0), (x1, y1) = self._p(x, y), self._p(x + side, y + side)
        img = None if info.get("kind") == "error" else self._view()
        if img is None:
            cv2.rectangle(self._canvas, (x0, y0), (x1, y1), CARD, -1)
            self._text("Kamera görüntüsü bekleniyor", x + side / 2, y + side / 2, 36, MUTED, align="c")
        else:
            if info.get("heat_on", True):
                img = self._heat.draw(img, 0, info.get("result"), info.get("threshold"))
            cv2.resize(img, (x1 - x0, y1 - y0), dst=self._canvas[y0:y1, x0:x1])
        color = TEXT if flash else COLORS.get(info.get("kind"), LINE)
        t = max(int((10 if flash else 6) * self._s), 2)
        cv2.rectangle(self._canvas, (x0 + t // 2, y0 + t // 2), (x1 - t // 2, y1 - t // 2), color, t)

    def _column(self, info):
        cv2.rectangle(self._canvas, (0, 0), self._canvas.shape[1::-1], BG, -1)
        self._box(X, 40, WIDTH, 260, CARD, 0)
        self._box(X, 40, 14, 260, COLORS.get(info.get("kind"), MUTED), 0)
        self._text(info.get("title", "HAZIRLANIYOR"), X + 54, 180, 96, TEXT, True, width=WIDTH - 94)
        self._text(info.get("hint", ""), X + 56, 248, 30, MUTED, width=WIDTH - 96)
        if info.get("score") is not None:
            self._score(info)
        elif info.get("taught") is not None:
            self._progress(info)
        if info.get("message"):
            self._text(info["message"], X, 650, 29, SOFT if info.get("ok", True) else TEXT,
                       not info.get("ok", True), width=WIDTH)
        keys = [KEYS[k] for k in info.get("keys", ()) if k in KEYS]
        if keys:
            top = 1040 - 72 * len(keys)
            self._box(X, top - 26, WIDTH, 2, LINE, 0)
            for i, (key, label) in enumerate(keys):
                y = top + 72 * i + 14
                self._box(X, y, 140, 54, BG, 4, LINE)
                self._text(key, X + 70, y + 37, 26, TEXT, False, "c")
                self._text(label, X + 168, y + 38, 29, MUTED)

    def _bar(self, fraction, color):
        self._box(X, 484, WIDTH, 16, CARD, 0)
        if fraction > 0:
            self._box(X, 484, WIDTH * min(fraction, 1.0), 16, color, 0)

    def _progress(self, info):
        n, goal = info["taught"], info.get("need", 10) + 5          # `need` is the minimum, five more are better
        self._text("Örnek sayısı", X, 450, 32, MUTED)
        self._text(f"{n} / {goal}", X + WIDTH - 10, 454, 56, TEXT, False, "r")
        self._bar(n / goal, SOFT)

    def _score(self, info):
        score, thr = info["score"], info.get("threshold") or 1e-9
        self._text("Kusur puanı", X, 450, 32, MUTED)
        self._text(tr(score), X + WIDTH - 10, 454, 56, TEXT, False, "r")
        self._bar(score / (2 * thr), COLORS["defect"] if info.get("kind") == "defect" else SOFT)
        x = X + WIDTH / 2                                           # the threshold is in the middle
        self._box(x - 1.5, 472, 3, 40, TEXT, 0)
        self._text(f"eşik {tr(thr)}", x, 548, 25, MUTED, align="c")
