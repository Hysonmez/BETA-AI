"""Classical enhancement: Fast DCP (haze) and LAB-CLAHE (low light). Input/output: BGR uint8.

Parameters were fixed on 2026-12-03 (measured with archive/scripts/evaluation/benchmark.py).
If these values change, the dataset must be regenerated and the models retrained.
"""
import cv2
import numpy as np

DCP = dict(patch=15, omega=0.85, t0=0.1, radius=60, eps=1e-3, sub=4)
CLAHE = dict(clip=3.0, grid=4, median=3)


def fast_dcp(img, patch=DCP["patch"], omega=DCP["omega"], t0=DCP["t0"],
             radius=DCP["radius"], eps=DCP["eps"], sub=DCP["sub"]):
    """Dark channel prior. The transmission map is estimated at 1/sub scale
    and brought back to full resolution with a fast guided filter."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // sub, h // sub), interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32) * (1.0 / 255.0)
    k = max(3, int(round(patch / sub)) | 1)   # patch size scaled to the small resolution
    kernel = np.ones((k, k), np.uint8)
    b, g, r = cv2.split(small)
    dark = cv2.erode(cv2.min(cv2.min(b, g), r), kernel)

    # Atmospheric light: mean of the brightest 0.1% pixels of the dark channel
    n = max(1, dark.size // 1000)
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    a = np.maximum(small.reshape(-1, 3)[idx].mean(axis=0), 0.1)

    norm = cv2.min(cv2.min(b * float(1 / a[0]), g * float(1 / a[1])), r * float(1 / a[2]))
    t = 1.0 - omega * cv2.erode(norm, kernel)

    guide = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    size = (2 * max(1, radius // sub) + 1,) * 2

    def mean(x):
        return cv2.boxFilter(x, -1, size)

    mg, mt = mean(guide), mean(t)
    ca = (mean(guide * t) - mg * mt) / (mean(guide * guide) - mg * mg + eps)
    cb = mt - ca * mg
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    full = cv2.resize(mean(ca), (w, h)) * gray + cv2.resize(mean(cb), (w, h))

    inv = 1.0 / np.clip(full, t0, 1.0)
    a255 = (float(a[0]) * 255, float(a[1]) * 255, float(a[2]) * 255, 0.0)
    out = cv2.subtract(img.astype(np.float32), a255)
    out = cv2.multiply(out, cv2.merge((inv, inv, inv)))
    return cv2.add(out, a255, dtype=cv2.CV_8U)


def lab_clahe(img, clip=CLAHE["clip"], grid=CLAHE["grid"], median=CLAHE["median"]):
    """Median filter, then CLAHE on the L channel of the LAB color space."""
    den = cv2.medianBlur(img, median)
    l, a, b = cv2.split(cv2.cvtColor(den, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
