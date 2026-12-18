"""Distance map and image score."""

from __future__ import annotations

import cv2
import numpy as np


def anomaly_map(min_sq, map_size, blur_sigma) -> np.ndarray:
    """(N,) squared distances -> (map_size, map_size) float32 distance map, Gaussian-smoothed."""
    m = np.sqrt(np.asarray(min_sq, np.float32)).reshape(map_size, map_size)
    return cv2.GaussianBlur(m, (0, 0), blur_sigma) if blur_sigma > 0 else m


def image_score(amap, topk) -> float:
    """Mean of the top-k values of the map."""
    flat = amap.ravel()
    k = max(1, min(int(topk), flat.size))
    return float(np.partition(flat, -k)[-k:].mean())
