"""Minimal IoU tracker that keeps enough history to measure approach speed.

The risk logic needs one number per object: how fast its bbox is growing. That
means every track carries a short history of (timestamp, box height). No Kalman
filter, no appearance model -- a corridor with a handful of static obstacles does
not need them, and every extra dependency has to survive on the board.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .detector import Detection, box_iou

HISTORY_SECONDS = 3.0


@dataclass
class Track:
    id: int
    cls_id: int
    box: np.ndarray
    hits: int = 1
    misses: int = 0
    history: deque = field(default_factory=deque)
    first_seen: float = 0.0
    last_seen: float = 0.0

    @property
    def height(self) -> float:
        return float(self.box[3] - self.box[1])

    @property
    def bottom_center(self) -> tuple[float, float]:
        return float((self.box[0] + self.box[2]) / 2.0), float(self.box[3])

    def remember(self, timestamp: float) -> None:
        self.last_seen = timestamp
        self.history.append((timestamp, self.height))
        cutoff = timestamp - HISTORY_SECONDS
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

    def growth_rate(self, now: float, window_s: float = 1.0) -> float:
        """Relative bbox-height growth per second over the last window.

        Positive means the object is getting bigger, i.e. closer. Returns 0.0
        when there is not enough history to say anything.
        """
        samples = [(t, h) for t, h in self.history if t >= now - window_s]
        if len(samples) < 2:
            return 0.0
        t0, h0 = samples[0]
        dt = now - t0
        if dt <= 1e-6 or h0 <= 1e-6:
            return 0.0
        return (self.height - h0) / h0 / dt

    def time_to_contact(self, now: float, window_s: float = 1.0) -> float | None:
        """Seconds until contact, assuming constant closing speed.

        Since h ~ 1/distance, (dh/dt)/h = v/d, so ttc = 1 / growth_rate.
        """
        rate = self.growth_rate(now, window_s)
        return 1.0 / rate if rate > 1e-6 else None


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.25, max_misses: int = 8) -> None:
        self.iou_threshold = iou_threshold
        self.max_misses = max_misses
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, detections: list[Detection], timestamp: float) -> list[Track]:
        pairs = []
        for ti, track in enumerate(self.tracks):
            for di, det in enumerate(detections):
                if det.cls_id != track.cls_id:
                    continue
                score = box_iou(track.box, det.box)
                if score >= self.iou_threshold:
                    pairs.append((score, ti, di))
        pairs.sort(reverse=True)

        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        for score, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            track = self.tracks[ti]
            det = detections[di]
            track.box = det.box
            track.hits += 1
            track.misses = 0
            track.remember(timestamp)
            used_tracks.add(ti)
            used_dets.add(di)

        survivors = []
        for ti, track in enumerate(self.tracks):
            if ti not in used_tracks:
                track.misses += 1
                if track.misses > self.max_misses:
                    continue
            survivors.append(track)
        self.tracks = survivors

        for di, det in enumerate(detections):
            if di in used_dets:
                continue
            track = Track(
                id=self._next_id,
                cls_id=det.cls_id,
                box=det.box,
                first_seen=timestamp,
            )
            track.remember(timestamp)
            self._next_id += 1
            self.tracks.append(track)

        return [t for t in self.tracks if t.misses == 0]

    def confirmed(self, min_hits: int) -> list[Track]:
        return [t for t in self.tracks if t.hits >= min_hits and t.misses == 0]

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
