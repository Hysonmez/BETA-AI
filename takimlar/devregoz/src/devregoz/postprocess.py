"""Raw model outputs -> validated detections.

Output adapters (manifest.output.format):
- ti_dets_labels: TI MMDeploy export, two named outputs. dets float32 (N,5) [x1,y1,x2,y2,score]
  (optional leading batch axis of 1) and labels int (N,). Observed on the TI 416 sample on CPU.

Result: (N,6) float64 [x1,y1,x2,y2,score,class] in model pixel space, score descending (stable),
clipped to [0,size]. Rows below `conf` (including zero/negative padding rows) are dropped first;
any remaining non-finite value, non-integer/out-of-range class or score > 1 raises OutputError.
Boxes with zero area after clipping are dropped and counted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .metrics import iou_matrix

EMPTY = np.zeros((0, 6), np.float64)


class OutputError(ValueError):
    """The model output does not match the declared contract."""


@dataclass
class Parsed:
    dets: np.ndarray
    dropped_zero_area: int = 0


def _squeeze_batch(a: np.ndarray, ndim: int, name: str) -> np.ndarray:
    a = np.asarray(a)
    while a.ndim > ndim:
        if a.shape[0] != 1:
            raise OutputError(f"{name}: batch axis must be 1, got shape {a.shape}")
        a = a[0]
    if a.ndim != ndim:
        raise OutputError(f"{name}: expected {ndim}D after removing batch axes, got {a.shape}")
    return a


def one_label_per_part(rows: np.ndarray, iou: float) -> np.ndarray:
    """Detections (score descending) at the live threshold: drop a box that overlaps a better one, whatever its class.

    The model's own NMS works per class, so one part could show two labels (USB and HDMI). Real parts in
    the training labels never overlap by more than 0.27 IoU. Used for display, counts, precision and recall;
    mAP is computed on the model's own boxes.
    """
    clash = iou_matrix(rows[:, :4], rows[:, :4]) > iou
    keep: list = []
    for i in range(rows.shape[0]):
        if not clash[i, keep].any():
            keep.append(i)
    return rows[keep]


def finalize(rows: np.ndarray, conf: float, num_classes: int, size_px: int, max_det: int) -> Parsed:
    """Common validation for (N,6) rows in model space."""
    rows = np.asarray(rows, dtype=np.float64).reshape(-1, 6)
    if np.isnan(rows[:, 4]).any():
        raise OutputError("score is NaN")
    rows = rows[rows[:, 4] >= conf]
    if rows.shape[0] == 0:
        return Parsed(EMPTY.copy())
    if not np.isfinite(rows).all():
        raise OutputError("non-finite value in detections above threshold")
    if (rows[:, 4] > 1.0).any():
        raise OutputError("score > 1")
    cls = rows[:, 5]
    if (cls != np.round(cls)).any() or (cls < 0).any() or (cls >= num_classes).any():
        raise OutputError(f"class id outside 0..{num_classes - 1} or not an integer")
    rows[:, 0:4] = np.clip(rows[:, 0:4], 0.0, float(size_px))
    keep = (rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1])
    dropped = int((~keep).sum())
    rows = rows[keep]
    order = np.argsort(-rows[:, 4], kind="stable")[:max_det]
    return Parsed(rows[order], dropped)


def parse_ti_dets_labels(outputs: Dict[str, np.ndarray], conf: float, num_classes: int,
                         size_px: int, max_det: int) -> Parsed:
    if "dets" not in outputs or "labels" not in outputs:
        raise OutputError(f"expected outputs 'dets' and 'labels', got {sorted(outputs)}")
    dets = np.asarray(outputs["dets"])
    labels = np.asarray(outputs["labels"])
    if dets.size == 0 and labels.size == 0:
        return Parsed(EMPTY.copy())
    dets = _squeeze_batch(dets, 2, "dets")
    labels = _squeeze_batch(labels, 1, "labels")
    if dets.shape[1] != 5:
        raise OutputError(f"dets must have 5 columns, got {dets.shape}")
    if dets.shape[0] != labels.shape[0]:
        raise OutputError(f"dets/labels length mismatch {dets.shape[0]} != {labels.shape[0]}")
    rows = np.column_stack([dets.astype(np.float64), labels.astype(np.float64)])
    return finalize(rows, conf, num_classes, size_px, max_det)
