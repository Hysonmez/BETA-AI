"""Frame geometry and input tensor preparation (hardware independent).

Contract: every frame is centre-cropped to a square (1280x720 -> x0=280, side=720;
stored 720x720 frames have offset 0) and resized to the model input (640). Boxes are mapped back
with x = x_model * side/size + x0, y = y_model * side/size + y0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class Geometry:
    x0_px: int
    y0_px: int
    side_px: int
    size_px: int

    @property
    def scale(self) -> float:
        """Original pixels -> model pixels."""
        return self.size_px / self.side_px


def geometry(width_px: int, height_px: int, size_px: int) -> Geometry:
    if width_px <= 0 or height_px <= 0 or size_px <= 0:
        raise ValueError(f"invalid frame/model size {width_px}x{height_px} -> {size_px}")
    side = min(width_px, height_px)
    return Geometry((width_px - side) // 2, (height_px - side) // 2, side, size_px)


def boxes_to_original(boxes: np.ndarray, g: Geometry) -> np.ndarray:
    """(N,4) xyxy in model space -> original frame pixels (float64)."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4) / g.scale
    b[:, [0, 2]] += g.x0_px
    b[:, [1, 3]] += g.y0_px
    return b


def boxes_to_model(boxes: np.ndarray, g: Geometry) -> np.ndarray:
    """(N,4) xyxy original pixels -> model space (float64)."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] -= g.x0_px
    b[:, [1, 3]] -= g.y0_px
    return b * g.scale


def crop_resize(img: np.ndarray, g: Geometry) -> np.ndarray:
    """HxWx3 uint8 -> size x size x 3 uint8 (cv2.INTER_LINEAR)."""
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError(f"expected HxWx3 uint8 frame, got {img.shape} {img.dtype}")
    c = img[g.y0_px:g.y0_px + g.side_px, g.x0_px:g.x0_px + g.side_px]
    if c.shape[0] != g.side_px or c.shape[1] != g.side_px:
        raise ValueError(f"crop {c.shape[:2]} does not match geometry {g}")
    if g.side_px == g.size_px:
        return np.ascontiguousarray(c)
    import cv2  # board system package; imported only when resizing is needed

    return cv2.resize(c, (g.size_px, g.size_px), interpolation=cv2.INTER_LINEAR)


def to_tensor(img_sq: np.ndarray, color: str, mean: Sequence[float], scale: Sequence[float],
              dtype: str) -> np.ndarray:
    """size x size x 3 BGR uint8 -> 1x3xHxW, x' = (x - mean) * scale, channel order per `color`."""
    import cv2  # board system package

    order = (0, 1, 2) if color == "BGR" else (2, 1, 0)
    h, w = img_sq.shape[:2]
    out = np.empty((1, 3, h, w), np.uint8 if dtype == "uint8" else np.float32)
    for k, c in enumerate(order):  # plane by plane with cv2: several times faster on the board than numpy broadcasting
        plane = cv2.extractChannel(img_sq, c)
        if dtype == "uint8":
            out[0, k] = plane
        elif mean[k] == 0 and scale[k] == 1:
            cv2.add(plane, 0, dst=out[0, k], dtype=cv2.CV_32F)
        else:
            out[0, k] = (plane.astype(np.float32) - np.float32(mean[k])) * np.float32(scale[k])
    return out


def prepare(img: np.ndarray, size_px: int, color: str, mean, scale, dtype: str) -> Tuple[np.ndarray, Geometry]:
    h, w = img.shape[:2]
    g = geometry(w, h, size_px)
    return to_tensor(crop_resize(img, g), color, mean, scale, dtype), g
