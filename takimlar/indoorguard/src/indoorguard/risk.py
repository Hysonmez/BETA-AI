"""Turn tracked objects into a warning level.

Two questions, in order:

  1. Is the object in the passage zone? (its floor-contact point inside the
     calibrated polygon)
  2. Is it getting bigger, i.e. am I closing on it? (relative bbox growth)

Zone occupancy distinguishes "something is in the corridor" from "something is
beside the corridor". Growth distinguishes "there is an obstacle ahead" from
"that obstacle is about to matter", which is the relative-risk warning this
project is actually about.

A state machine with hysteresis keeps the output from flickering: a level has to
persist for N frames before it is reported, and clearing needs more evidence than
raising, because a missed warning is worse than a late all-clear.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import RiskConfig
from .tracker import Track

LEVEL_CLEAR = "clear"
LEVEL_OBSTACLE = "obstacle"
LEVEL_CLOSING = "closing"
LEVEL_URGENT = "urgent"

PRIORITY = {LEVEL_CLEAR: 0, LEVEL_OBSTACLE: 1, LEVEL_CLOSING: 2, LEVEL_URGENT: 3}

LABELS = {
    LEVEL_CLEAR: "YOL ACIK / path clear",
    LEVEL_OBSTACLE: "ENGEL / obstacle ahead",
    LEVEL_CLOSING: "YAKLASILIYOR / closing in",
    LEVEL_URGENT: "DUR / stop",
}


def point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Ray casting. Polygon may be convex or not, winding order irrelevant."""
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < x_cross:
                inside = not inside
    return inside


@dataclass(frozen=True)
class RiskAssessment:
    level: str
    label: str
    track_id: int | None = None
    class_name: str | None = None
    growth: float = 0.0
    ttc: float | None = None
    objects_in_zone: int = 0
    # True while the level is being held by hysteresis without fresh evidence
    held: bool = False

    @property
    def is_warning(self) -> bool:
        return self.level != LEVEL_CLEAR


class RiskEngine:
    def __init__(self, config: RiskConfig, class_names: tuple[str, ...],
                 zone_polygon: tuple[tuple[float, float], ...]) -> None:
        self.config = config
        self.class_names = class_names
        self.zone = list(zone_polygon)
        self.level = LEVEL_CLEAR
        self._pending = LEVEL_CLEAR
        self._streak = 0

    def zone_contains(self, point: tuple[float, float], frame_size: tuple[int, int]) -> bool:
        """point is in pixels, polygon in normalised coordinates."""
        w, h = frame_size
        return point_in_polygon((point[0] / w, point[1] / h), self.zone)

    def evaluate(self, tracks: list[Track], now: float,
                 frame_size: tuple[int, int] = (1280, 720)) -> RiskAssessment:
        act_on_ids = {i for i, name in enumerate(self.class_names)
                      if name in self.config.act_on}

        candidates: list[Track] = []
        for track in tracks:
            if track.cls_id not in act_on_ids:
                continue
            if track.hits < self.config.min_hits:
                continue
            if not self.zone_contains(track.bottom_center, frame_size):
                continue
            candidates.append(track)

        if not candidates:
            raw = LEVEL_CLEAR
            best, growth, ttc = None, 0.0, None
        else:
            scored = []
            for track in candidates:
                growth = track.growth_rate(now, self.config.window_s)
                scored.append((growth, track))
            scored.sort(key=lambda pair: pair[0], reverse=True)
            growth, best = scored[0]
            ttc = 1.0 / growth if growth > 1e-6 else None

            if growth >= self.config.growth_threshold:
                if ttc is not None and ttc <= self.config.ttc_warn_s:
                    raw = LEVEL_URGENT
                else:
                    raw = LEVEL_CLOSING
            else:
                raw = LEVEL_OBSTACLE

        level = self._apply_hysteresis(raw)

        # report the object that drives the current level, not just the fastest
        if level == LEVEL_CLEAR:
            best = None
        elif best is not None:
            growth = best.growth_rate(now, self.config.window_s)
            ttc = 1.0 / growth if growth > 1e-6 else None
        else:
            growth, ttc = 0.0, None

        return RiskAssessment(
            level=level,
            label=LABELS[level],
            track_id=best.id if best else None,
            class_name=self.class_names[best.cls_id] if best else None,
            growth=float(growth),
            ttc=ttc,
            objects_in_zone=len(candidates),
            held=(level != raw),
        )

    def _apply_hysteresis(self, raw: str) -> str:
        if raw == self.level:
            self._pending = raw
            self._streak = 0
            return self.level

        if raw == self._pending:
            self._streak += 1
        else:
            self._pending = raw
            self._streak = 1

        needed = self.config.clear_frames if raw == LEVEL_CLEAR else self.config.confirm_frames
        if self._streak >= needed:
            self.level = raw
            self._streak = 0
        return self.level

    def reset(self) -> None:
        self.level = LEVEL_CLEAR
        self._pending = LEVEL_CLEAR
        self._streak = 0
