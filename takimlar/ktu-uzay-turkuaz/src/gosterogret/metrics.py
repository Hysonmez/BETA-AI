"""Metrics without sklearn (it may be missing from the reference image)."""

from __future__ import annotations

import numpy as np


def auroc(scores, labels) -> float:
    """Rank-based AUROC (Mann-Whitney U) with average ranks for ties. labels: 1 = defect."""
    scores = np.asarray(scores, np.float64)
    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC needs both classes")
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(s), np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def percentile(values, q) -> float:
    values = np.asarray(values, np.float64)
    return float(np.percentile(values, q)) if values.size else float("nan")
