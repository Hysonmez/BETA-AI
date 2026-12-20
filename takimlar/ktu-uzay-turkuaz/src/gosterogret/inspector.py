"""Teach / finish / inspect state machine used by the live application."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .config import Config
from .memory import MemoryBank
from .scoring import anomaly_map, image_score

EMPTY, TEACHING, READY = "EMPTY", "TEACHING", "READY"


@dataclass
class Result:
    score: float
    is_defect: "bool | None"    # None until a threshold exists
    amap: np.ndarray            # (map_size, map_size)
    t_extract_ms: float
    t_search_ms: float


class Inspector:
    """State machine: EMPTY -> TEACHING -> READY.

    `extractor` needs `.extract(bgr) -> (N, D)`; it can be None when features are passed in
    directly with teach_features / inspect_features (evaluation and PC experiments).
    """

    def __init__(self, extractor, cfg: Config):
        self.extractor = extractor
        self.cfg = cfg
        self.bank = MemoryBank(cfg.emb_dim, cfg.bank_max, cfg.bank_policy, cfg.seed)
        self.reset()

    def reset(self) -> None:
        self.bank.clear()
        self._pending = []          # held-out calibration features (last calib_images)
        self.threshold = None
        self.calib_scores = []
        self.n_taught = 0
        self.state = EMPTY

    def _extract(self, bgr):
        t0 = time.perf_counter()
        f = self.extractor.extract(bgr)
        return f, (time.perf_counter() - t0) * 1000.0

    # -- teaching ---------------------------------------------------------------
    def teach_features(self, feats) -> int:
        if self.state == READY:     # teaching again after finish: extend the model, drop threshold
            self.threshold = None
        self.state = TEACHING
        self.n_taught += 1
        self._pending.append(feats)
        added = 0
        while len(self._pending) > self.cfg.calib_images:
            added += self.bank.add_image(self._pending.pop(0))
        return added

    def teach(self, bgr) -> int:
        """Adds a good sample. Returns number of new patches stored (saturation signal)."""
        feats, _ = self._extract(bgr)
        return self.teach_features(feats)

    def finish(self) -> float:
        """Scores the calibration images against the bank built WITHOUT them, sets
        threshold = mean + threshold_sigma * std, then adds them to the bank. Returns threshold."""
        if self.n_taught == 0:
            raise RuntimeError("nothing taught")
        pending, self._pending = self._pending, []
        if len(self.bank) == 0:     # too few images to hold any out: use the first one as the bank
            self.bank.add_image(pending.pop(0))
        scores = [self.score_features(f)[0] for f in pending]
        for f in pending:
            self.bank.add_image(f)
        if scores:
            s = np.asarray(scores, np.float64)
            self.threshold = float(s.mean() + self.cfg.threshold_sigma * max(s.std(), 1e-6 * s.mean()))
        else:
            self.threshold = None
        self.calib_scores = scores
        self.state = READY
        return self.threshold

    # -- inspection -------------------------------------------------------------
    def score_features(self, feats):
        t0 = time.perf_counter()
        amap = anomaly_map(self.bank.min_dists(feats), self.cfg.map_size, self.cfg.blur_sigma)
        score = image_score(amap, self.cfg.topk)
        return score, amap, (time.perf_counter() - t0) * 1000.0

    def inspect_features(self, feats, t_extract_ms=0.0) -> Result:
        if self.state != READY:
            raise RuntimeError(f"inspect needs READY state, current: {self.state}")
        score, amap, t_search = self.score_features(feats)
        is_defect = None if self.threshold is None else bool(score > self.threshold)
        return Result(score, is_defect, amap, t_extract_ms, t_search)

    def inspect(self, bgr) -> Result:
        feats, t_ext = self._extract(bgr)
        return self.inspect_features(feats, t_ext)
