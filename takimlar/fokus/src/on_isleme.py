"""Kamera ve harita kareleri için hafif, deterministik ön işleme yardımcıları."""

from __future__ import annotations

import cv2
import numpy as np

IMAGENET_ORTALAMA = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def goruntu_hazirla(bgr_goruntu: np.ndarray, hedef_boyut: int = 224) -> np.ndarray:
    """OpenCV BGR karesini (1, 3, H, W) ImageNet-normalize float32 tensöre dönüştürür."""
    if bgr_goruntu is None or bgr_goruntu.size == 0:
        raise ValueError("Boş görüntü verisi alındı.")

    h, w = bgr_goruntu.shape[:2]
    if h != hedef_boyut or w != hedef_boyut:
        interpolasyon = cv2.INTER_AREA if (h > hedef_boyut or w > hedef_boyut) else cv2.INTER_LINEAR
        bgr_goruntu = cv2.resize(bgr_goruntu, (hedef_boyut, hedef_boyut), interpolation=interpolasyon)

    rgb = cv2.cvtColor(bgr_goruntu, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    chw = np.transpose(rgb, (2, 0, 1))
    chw = (chw - IMAGENET_ORTALAMA) / IMAGENET_STD
    return np.ascontiguousarray(chw[np.newaxis, ...], dtype=np.float32)


def l2_normalize(vektor: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """CPU tarafında L2 normalizasyonu (NPU grafiğinin bölünmesini önlemek için ONNX dışında)."""
    vektor = np.asarray(vektor, dtype=np.float32)
    norm = np.linalg.norm(vektor, axis=-1, keepdims=True)
    return vektor / np.maximum(norm, eps)
