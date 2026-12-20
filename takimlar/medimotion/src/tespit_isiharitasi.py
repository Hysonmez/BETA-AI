"""Tespit kutusu ve skorundan saydam, renkli bir görsel kaplama üretir."""
import cv2
import numpy as np


_AXIS = np.linspace(-1, 1, 64, dtype=np.float32)
_PROFILE = np.maximum(0, 1 - (_AXIS[:, None] ** 2 + _AXIS[None, :] ** 2))
_PROFILE /= _PROFILE.max()
_COLORS = cv2.applyColorMap(np.uint8(_PROFILE * 255), cv2.COLORMAP_TURBO)


def paint_detection_heat(image, box, confidence, opacity=.45):
    """Blend a soft highlight inside a detection box, preserving its background.

    This visual uses the box and score, without pixel-level model attribution.
    Coordinates are clipped before allocating arrays for the visible region.
    """
    if not np.isfinite([*box, confidence, opacity]).all():
        return
    h, w = image.shape[:2]
    left, top, right, bottom = box
    x1, y1 = max(0, int(np.floor(left))), max(0, int(np.floor(top)))
    x2, y2 = min(w, int(np.ceil(right))), min(h, int(np.ceil(bottom)))
    strength = float(np.clip(confidence, 0, 1)) * float(np.clip(opacity, 0, 1))
    if x2 <= x1 or y2 <= y1 or strength == 0:
        return
    size = (x2 - x1, y2 - y1)
    colors = cv2.resize(_COLORS, size, interpolation=cv2.INTER_LINEAR)
    alpha = cv2.resize(_PROFILE, size, interpolation=cv2.INTER_LINEAR) * strength
    region = image[y1:y2, x1:x2]
    cv2.blendLinear(region, colors, 1 - alpha, alpha, dst=region)
