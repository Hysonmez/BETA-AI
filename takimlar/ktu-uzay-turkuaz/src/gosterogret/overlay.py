"""Draws the anomaly heat map and status on a frame."""

from __future__ import annotations

import cv2
import numpy as np

GREEN, RED, GRAY, WHITE = (60, 200, 60), (40, 40, 230), (170, 170, 170), (255, 255, 255)


def heat(amap, size, vmax):
    a = np.clip(amap / max(vmax, 1e-9), 0, 1)
    a = cv2.resize((a * 255).astype(np.uint8), size, interpolation=cv2.INTER_LINEAR)
    return cv2.applyColorMap(a, cv2.COLORMAP_JET), a


def draw(bgr, result=None, state_text="", lines=(), threshold=None):
    """Returns a copy of `bgr` with the heat map blended where the map is high, plus text."""
    out = bgr.copy()
    h, w = out.shape[:2]
    color = GRAY
    if result is not None:
        vmax = threshold * 1.5 if threshold else float(result.amap.max()) or 1.0
        hm, a = heat(result.amap, (w, h), vmax)
        alpha = (a.astype(np.float32) / 255.0 * 0.6)[..., None]
        out = (out * (1 - alpha) + hm * alpha).astype(np.uint8)
        if result.is_defect is True:
            color = RED
        elif result.is_defect is False:
            color = GREEN
    cv2.rectangle(out, (0, 0), (w - 1, h - 1), color, 8)
    cv2.rectangle(out, (0, 0), (w, 34 + 24 * len(lines)), (0, 0, 0), -1)
    cv2.putText(out, state_text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color if result else WHITE, 2)
    for i, line in enumerate(lines):
        cv2.putText(out, line, (12, 54 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
    return out
