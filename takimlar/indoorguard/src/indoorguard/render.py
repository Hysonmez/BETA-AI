"""Draw the zone, the tracks and the warning banner onto a frame.

Kept free of OpenCV window calls so it works headless on the board; the Flask
stream does the showing.
"""

from __future__ import annotations

import cv2
import numpy as np

from .risk import LEVEL_CLEAR, LEVEL_CLOSING, LEVEL_OBSTACLE, LEVEL_URGENT, RiskAssessment
from .tracker import Track

COLORS = {
    LEVEL_CLEAR: (90, 200, 90),
    LEVEL_OBSTACLE: (0, 200, 255),
    LEVEL_CLOSING: (0, 120, 255),
    LEVEL_URGENT: (60, 60, 235),
}

BGR_WHITE = (245, 245, 245)


def _zone_points(zone: tuple[tuple[float, float], ...], width: int, height: int) -> np.ndarray:
    return np.array([[int(x * width), int(y * height)] for x, y in zone], dtype=np.int32)


def draw_overlay(
    frame: np.ndarray,
    tracks: list[Track],
    assessment: RiskAssessment,
    zone: tuple[tuple[float, float], ...],
    class_names: tuple[str, ...],
    fps: float = 0.0,
) -> np.ndarray:
    out = frame.copy()
    height, width = out.shape[:2]
    color = COLORS[assessment.level]

    # passage zone
    pts = _zone_points(zone, width, height)
    fainter = tuple(int(c * 0.55) for c in color)
    cv2.polylines(out, [pts], isClosed=True, color=fainter, thickness=2)

    # tracks
    for track in tracks:
        x1, y1, x2, y2 = (int(v) for v in track.box)
        name = class_names[track.cls_id] if 0 <= track.cls_id < len(class_names) else "?"
        growth = track.growth_rate(track.last_seen, 1.0)
        is_target = assessment.track_id == track.id
        thickness = 4 if is_target else 2
        cv2.rectangle(out, (x1, y1), (x2, y2), color if is_target else BGR_WHITE, thickness)
        text = f"#{track.id} {name} {growth:+.2f}/s"
        cv2.putText(out, text, (x1 + 4, max(18, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color if is_target else BGR_WHITE, 2)
        # floor contact point used for the zone test
        cx, cy = (int(v) for v in track.bottom_center)
        cv2.circle(out, (cx, cy), 5, color, -1)

    # banner
    banner = assessment.label
    if assessment.held:
        banner += " (held)"
    if assessment.ttc is not None and assessment.ttc < 99:
        banner += f"   ~{assessment.ttc:.1f} s"
    if fps:
        banner += f"   ({fps:.0f} fps)"

    (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.rectangle(out, (0, 0), (tw + 24, th + 24), (25, 25, 25), -1)
    cv2.rectangle(out, (0, 0), (tw + 24, th + 24), color, 2)
    cv2.putText(out, banner, (12, th + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    if assessment.objects_in_zone > 1:
        cv2.putText(out, f"{assessment.objects_in_zone} in zone", (12, th + 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return out
