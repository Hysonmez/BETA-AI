"""Detection and counting metrics (definitions in docs/olcum.md). Pure numpy, float64 throughout.

AP50 follows COCOeval for one IoU threshold: detections of a class are sorted by score (stable,
image order on ties), each is matched to the best still-unmatched ground truth of the same class
with IoU >= 0.5, precision is made monotone and sampled at 101 recall points. A class without
ground truth in a subset is excluded (None). Accumulation is float64: float32 recall made
9/10 = 0.8999999 miss the 0.9 recall point.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

Ratio = Dict[str, Optional[float]]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), np.float64)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, np.finfo(np.float64).eps)


def ap_101(tp: np.ndarray, n_gt: int) -> float:
    if n_gt <= 0:
        raise ValueError("AP is undefined without ground truth")
    tp = np.asarray(tp, np.float64)
    if tp.size == 0:
        return 0.0
    ctp = np.cumsum(tp, dtype=np.float64)
    cfp = np.cumsum(1.0 - tp, dtype=np.float64)
    recall = ctp / n_gt
    precision = ctp / (ctp + cfp + np.spacing(1))
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    thresholds = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(recall, thresholds, side="left")
    sampled = np.where(idx < precision.size, precision[np.minimum(idx, precision.size - 1)], 0.0)
    return float(sampled.mean())


def _match_class(preds: Sequence[np.ndarray], gts: Sequence[np.ndarray], c: int, iou_thr: float,
                 conf: float = 0.0):
    """Returns (scores, tp flags, n_gt) for class c over all images, in COCO order."""
    scores: List[float] = []
    flags: List[int] = []
    n_gt = 0
    for p, g in zip(preds, gts, strict=False):
        gc = g[g[:, 0] == c, 1:5] if g.size else np.zeros((0, 4))
        pc = p[(p[:, 5] == c) & (p[:, 4] >= conf)] if p.size else np.zeros((0, 6))
        n_gt += gc.shape[0]
        if pc.shape[0] == 0:
            continue
        pc = pc[np.argsort(-pc[:, 4], kind="stable")]
        ious = iou_matrix(pc[:, :4], gc)
        used = np.zeros(gc.shape[0], bool)
        for k in range(pc.shape[0]):
            hit = 0
            free = np.where(~used)[0]
            if free.size:
                j = free[np.argmax(ious[k, free])]
                if ious[k, j] >= iou_thr:
                    used[j] = True
                    hit = 1
            scores.append(float(pc[k, 4]))
            flags.append(hit)
    return np.asarray(scores, np.float64), np.asarray(flags, np.float64), n_gt


def per_class_ap(preds, gts, nc: int, iou_thr: float = 0.5) -> Dict[int, Optional[float]]:
    """preds[i]: (N,6) [x1,y1,x2,y2,score,class]; gts[i]: (M,5) [class,x1,y1,x2,y2]."""
    out: Dict[int, Optional[float]] = {}
    for c in range(nc):
        scores, flags, n_gt = _match_class(preds, gts, c, iou_thr)
        if n_gt == 0:
            out[c] = None
            continue
        order = np.argsort(-scores, kind="mergesort")
        out[c] = ap_101(flags[order], n_gt)
    return out


def support(gts, nc: int) -> List[int]:
    return [int(sum(int((g[:, 0] == c).sum()) for g in gts if g.size)) for c in range(nc)]


def mean_ap(aps: Dict[int, Optional[float]]) -> Optional[float]:
    v = [a for a in aps.values() if a is not None]
    return float(np.mean(np.asarray(v, np.float64))) if v else None


def _ratio(num: float, den: float) -> Optional[float]:
    return float(num) / float(den) if den else None


def prf(preds, gts, nc: int, conf: float, iou_thr: float = 0.5) -> Ratio:
    tp = fp = n_gt = 0
    for c in range(nc):
        _, flags, ng = _match_class(preds, gts, c, iou_thr, conf)
        tp += int(flags.sum())
        fp += int(flags.size - flags.sum())
        n_gt += ng
    p, r = _ratio(tp, tp + fp), _ratio(tp, n_gt)
    f1 = 2 * p * r / (p + r) if p is not None and r is not None and (p + r) > 0 else None
    return {"precision": p, "recall": r, "f1": f1, "tp": float(tp), "fp": float(fp), "fn": float(n_gt - tp)}


def counts(dets: np.ndarray, nc: int, conf: float) -> np.ndarray:
    if dets.size == 0:
        return np.zeros(nc, int)
    d = dets[dets[:, 4] >= conf]
    return np.bincount(d[:, 5].astype(int), minlength=nc)[:nc] if d.size else np.zeros(nc, int)


def gt_counts(g: np.ndarray, nc: int) -> np.ndarray:
    return np.bincount(g[:, 0].astype(int), minlength=nc)[:nc] if g.size else np.zeros(nc, int)


def count_metrics(preds, gts, nc: int, conf: float) -> Ratio:
    """Exact count = all class counts right; MAE = sum|pred-gt| / (classes * N); negative FP per empty image."""
    exact = exact_board = n_board = neg_boxes = n_neg = abs_err = 0
    for p, g in zip(preds, gts, strict=False):
        pc, gc = counts(p, nc, conf), gt_counts(g, nc)
        ok = bool((pc == gc).all())
        exact += ok
        abs_err += int(np.abs(pc - gc).sum())
        if g.shape[0] == 0:
            n_neg += 1
            neg_boxes += int(pc.sum())
        else:
            n_board += 1
            exact_board += ok
    n = len(gts)
    return {"sayim_tam_dogruluk": _ratio(exact, n), "sayim_tam_dogruluk_kartli": _ratio(exact_board, n_board),
            "sayim_mae": _ratio(abs_err, nc * n), "negatif_fp_goruntu_basi": _ratio(neg_boxes, n_neg),
            "sayim_tam_pay": float(exact), "sayim_payda": float(n), "negatif_payda": float(n_neg)}


def percentile(v: Sequence[float], q: float) -> Optional[float]:
    return float(np.percentile(np.asarray(v, np.float64), q)) if len(v) else None
