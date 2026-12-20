"""Operatör olayları. expected.json okunmaz.

Kaynak: origin/feature/ai-vision src/vision/events.py
Standart kütüphane. expected.json okunmaz.
"""

import json
from pathlib import Path


def read_events(path, slots):
    events = {}
    if path is None:
        return events
    for line in Path(path).read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        if set(row) != {"frame_id", "event_type", "visibility"}:
            raise ValueError("unexpected input fields")
        i, vis = row["frame_id"], row["visibility"]
        if type(i) is not int or i < 0 or i in events:
            raise ValueError("invalid or repeated frame")
        if row["event_type"] not in ("OBSERVE", "INSTALL", "REMOVE", "CHANGE", "CLOSE", "RECHECK"):
            raise ValueError("event")
        if not isinstance(vis, dict) or set(vis) - set(slots):
            raise ValueError("unknown slot")
        if any(x not in ("VISIBLE", "OCCLUDED", "UNKNOWN") for x in vis.values()):
            raise ValueError("visibility")
        events[i] = row["event_type"], vis
    return events
