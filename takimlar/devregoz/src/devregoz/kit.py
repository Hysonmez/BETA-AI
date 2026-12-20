"""Live counting and automatic board recognition (demo only; evaluation counts each frame on its own).

model/beklenen.json: {"profiller": {"zybo": {"entegre": 9, "usb_a": 2, ...}, ...}} with all
classes given explicitly as non-negative integers (bool rejected). The board is recognised from the
counts themselves: shared parts / all parts, at least MATCH_MIN and MARGIN_MIN ahead of the next board.
Otherwise the demo only counts.
"""
from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

WINDOW_S = 1.0  # time based, so the count lag is the same on the accelerator and on the CPU
MATCH_MIN, KEEP_MIN, MARGIN_MIN = 0.65, 0.55, 0.10  # recognise, keep (no flicker), lead over the second board


class ProfileError(ValueError):
    pass


def load_profiles(path: Path, classes: List[str]) -> Dict[str, Dict[str, int]]:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise ProfileError(f"beklenen.json unreadable: {e}") from e
    profiles = d.get("profiller") if isinstance(d, dict) else None
    if not isinstance(profiles, dict) or not profiles:
        raise ProfileError("beklenen.json needs a non-empty 'profiller' object")
    for name, p in profiles.items():
        if not isinstance(p, dict) or sorted(p) != sorted(classes):
            raise ProfileError(f"profile '{name}' must list exactly the classes {classes}")
        for k, v in p.items():
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ProfileError(f"profile '{name}.{k}' must be a non-negative integer, got {v!r}")
    return profiles


def similarity(counts: np.ndarray, expected: np.ndarray) -> float:
    """Shared parts / all parts: 1.0 for identical counts, 0.0 when no class is common."""
    total = int(np.maximum(counts, expected).sum())
    return float(np.minimum(counts, expected).sum()) / total if total else 0.0


class LiveCounter:
    """Rolling median of per-frame class counts; names the board whose expected counts fit best."""

    def __init__(self, classes: List[str], profiles: Dict[str, Dict[str, int]], window_s: float = WINDOW_S):
        self.classes = classes
        self.expected = {n: np.array([p[c] for c in classes], int) for n, p in profiles.items()}
        self.window_s = window_s
        self.buf: Deque[Tuple[float, np.ndarray]] = deque()
        self.first_s: Optional[float] = None
        self.board: Optional[str] = None
        self.score = 0.0
        self.best: Tuple[float, Optional[str]] = (0.0, None)  # closest profile, also below the limit

    def reset(self) -> None:
        self.buf.clear()
        self.first_s = self.board = None
        self.score = 0.0
        self.best = (0.0, None)

    def update(self, counts: np.ndarray, now_s: Optional[float] = None) -> np.ndarray:
        now_s = time.monotonic() if now_s is None else now_s
        if self.first_s is None:
            self.first_s = now_s
        self.buf.append((now_s, np.asarray(counts, int)))
        while now_s - self.buf[0][0] > self.window_s:
            self.buf.popleft()
        med = np.median(np.stack([c for _, c in self.buf]), axis=0).round().astype(int)
        if now_s - self.first_s >= self.window_s:
            self._identify(med)
        return med

    def _identify(self, counts: np.ndarray) -> None:
        ranked = sorted(((similarity(counts, e), n) for n, e in self.expected.items()), reverse=True)
        score, name = self.best = ranked[0] if ranked else (0.0, None)
        second = ranked[1][0] if len(ranked) > 1 else 0.0
        if score < (KEEP_MIN if name == self.board else MATCH_MIN):
            name, score = None, 0.0
        elif name != self.board and score - second < MARGIN_MIN:
            if self.board is None or similarity(counts, self.expected[self.board]) < KEEP_MIN:
                name, score = None, 0.0
            else:
                name, score = self.board, similarity(counts, self.expected[self.board])
        self.board, self.score = name, score

    def rows(self, counts: np.ndarray) -> List[dict]:
        """Per class {sinif, bulunan, beklenen, durum}; without a recognised board durum is sayim."""
        exp = self.expected.get(self.board)
        out = []
        for i, c in enumerate(self.classes):
            got, want = int(counts[i]), None if exp is None else int(exp[i])
            state = "sayim" if want is None else "ok" if got == want else "eksik" if got < want else "fazla"
            out.append({"sinif": c, "bulunan": got, "beklenen": want, "durum": state})
        return out
