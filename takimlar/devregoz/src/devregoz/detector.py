"""Shared inference path: preprocess -> runtime -> output adapter -> back to frame coordinates.

evaluate, demo and bench all call Detector (one code path; test U04).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from . import postprocess, preprocess
from .manifest import Manifest
from .runtime import Runtime


@dataclass
class Result:
    dets: np.ndarray                                   # (N,6) original frame pixels, float64
    ms: Dict[str, float] = field(default_factory=dict)  # pre, infer, post, total
    dropped_zero_area: int = 0
    ti: Optional[Dict[str, float]] = None


def parse(m: Manifest, outputs: Dict[str, np.ndarray], conf: float) -> postprocess.Parsed:
    return postprocess.parse_ti_dets_labels(outputs, conf, m.num_classes, m.input_size_px, m.max_det)


class Detector:
    def __init__(self, m: Manifest, mode: str = "tidl", runtime: Optional[Runtime] = None):
        self.m = m
        self.runtime = runtime if runtime is not None else Runtime(m, mode)

    def __call__(self, img: np.ndarray, conf: float) -> Result:
        m = self.m
        t0 = time.perf_counter_ns()
        x, g = preprocess.prepare(img, m.input_size_px, m.color, m.mean, m.scale, m.dtype)
        t1 = time.perf_counter_ns()
        outputs = self.runtime.run(x)
        t2 = time.perf_counter_ns()
        parsed = parse(m, outputs, conf)
        dets = parsed.dets
        if dets.shape[0]:
            dets[:, :4] = preprocess.boxes_to_original(dets[:, :4], g)
        t3 = time.perf_counter_ns()
        ms = {"pre": (t1 - t0) / 1e6, "infer": (t2 - t1) / 1e6, "post": (t3 - t2) / 1e6, "total": (t3 - t0) / 1e6}
        return Result(dets, ms, parsed.dropped_zero_area, self.runtime.stats())

    def close(self) -> None:
        self.runtime.close()
