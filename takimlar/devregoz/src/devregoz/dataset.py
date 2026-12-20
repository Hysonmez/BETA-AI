"""Test-set loading and strict validation (YOLO detection format).

Layout: <root>/siniflar.txt, goruntuler/<stem>.jpg, etiketler/<stem>.txt.
Name: <session>_<board>_<NNNN>.jpg, e.g. s03_uno_0007.jpg. The test set holds single-board or
empty scenes only: board is one of zybo, nucleo, o1, uno, yok. 'yok' <=> empty label file.
Every image is a 720x720 JPEG; every label file has an image and vice versa; every box lies
inside the image. Multi-board names (zybo-uno) are allowed only in training (training/split.py).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .manifest import CLASSES

TEST_NAME = re.compile(r"^(s0[1-4][ab]?)_(zybo|nucleo|o1|uno|yok)_(\d{4})$")
TRAIN_NAME = re.compile(r"^(s0[1-4][ab]?)_((?:zybo|nucleo|o1|uno|yok)(?:-(?:zybo|nucleo|o1|uno))*)_(\d{4})$")
BOARDS = ("zybo", "nucleo", "o1", "uno")
FRAME_SIDE_PX = 720
BOX_TOLERANCE_PX = 0.5


class DatasetError(ValueError):
    """Invalid dataset (CLI exit code 4)."""


@dataclass
class Sample:
    image: Path
    label: Path
    session: str
    boards: Tuple[str, ...]
    gt: np.ndarray  # (M,5) [class, x1, y1, x2, y2] in image pixels (float64); (0,5) if empty

    @property
    def subset(self) -> str:
        """Board name, or 'negatif' for an empty scene (test names hold one board)."""
        return "negatif" if self.boards == ("yok",) else "-".join(self.boards)


def parse_name(stem: str, pattern: re.Pattern = TEST_NAME) -> Tuple[str, Tuple[str, ...]]:
    m = pattern.match(stem)
    if not m:
        raise DatasetError(f"name does not match <session>_<board>_<NNNN>: {stem}")
    return m.group(1), tuple(m.group(2).split("-"))


def read_classes(root: Path) -> List[str]:
    p = Path(root) / "siniflar.txt"
    if not p.is_file():
        raise DatasetError(f"{p} missing")
    names = [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    if names != CLASSES:
        raise DatasetError(f"siniflar.txt {names} != {CLASSES}")
    return names


def parse_label(path: Path, w: int, h: int, nc: int) -> np.ndarray:
    if not path.is_file():
        raise DatasetError(f"label file missing (empty file for negatives): {path}")
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        f = line.split()
        if len(f) != 5:
            raise DatasetError(f"{path}:{n} needs 5 fields")
        if not re.fullmatch(r"\d+", f[0]):
            raise DatasetError(f"{path}:{n} class id must be a non-negative integer, got {f[0]!r}")
        c = int(f[0])
        if c >= nc:
            raise DatasetError(f"{path}:{n} class {c} outside 0..{nc - 1}")
        try:
            cx, cy, bw, bh = (float(x) for x in f[1:])
        except ValueError as e:
            raise DatasetError(f"{path}:{n} non-numeric value") from e
        if not all(math.isfinite(v) for v in (cx, cy, bw, bh)) or not (0 < bw <= 1 and 0 < bh <= 1):
            raise DatasetError(f"{path}:{n} invalid normalised box")
        x1, y1, x2, y2 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
        t = BOX_TOLERANCE_PX
        if x1 < -t or y1 < -t or x2 > w + t or y2 > h + t:
            raise DatasetError(f"{path}:{n} box leaves the image ({x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f})")
        rows.append([c, max(x1, 0.0), max(y1, 0.0), min(x2, float(w)), min(y2, float(h))])
    return np.asarray(rows, np.float64).reshape(-1, 5)


def jpeg_size(path: Path) -> Tuple[int, int]:
    """(width, height) of a decodable JPEG; raises DatasetError otherwise."""
    import cv2

    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size < 4 or raw[0] != 0xFF or raw[1] != 0xD8:
        raise DatasetError(f"not a JPEG: {path}")
    im = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if im is None:
        raise DatasetError(f"undecodable image: {path}")
    return im.shape[1], im.shape[0]


def load(root: Path, nc: int = len(CLASSES), size_fn: Callable[[Path], Tuple[int, int]] = jpeg_size,
         expected_count: Optional[int] = None, side_px: int = FRAME_SIDE_PX) -> List[Sample]:
    root = Path(root)
    read_classes(root)
    img_dir, lab_dir = root / "goruntuler", root / "etiketler"
    if not img_dir.is_dir() or not lab_dir.is_dir():
        raise DatasetError(f"{root} needs goruntuler/ and etiketler/")
    images = sorted(img_dir.iterdir())
    bad = [p.name for p in images if p.suffix != ".jpg"]
    if bad:
        raise DatasetError(f"only .jpg allowed in goruntuler/: {bad[:5]}")
    if not images:
        raise DatasetError(f"{img_dir} is empty")
    stems = [p.stem for p in images]
    labels = sorted(p.stem for p in lab_dir.iterdir() if p.suffix == ".txt")
    extra = sorted(set(labels) - set(stems))
    if extra or len(labels) != len(list(lab_dir.iterdir())):
        raise DatasetError(f"etiketler/ has files without images or non-.txt files: {extra[:5]}")
    if expected_count is not None and len(images) != expected_count:
        raise DatasetError(f"manifest test_set.count={expected_count} but found {len(images)} images")
    out = []
    for im in images:
        session, boards = parse_name(im.stem)
        w, h = size_fn(im)
        if (w, h) != (side_px, side_px):
            raise DatasetError(f"{im.name} is {w}x{h}, expected {side_px}x{side_px}")
        gt = parse_label(lab_dir / f"{im.stem}.txt", w, h, nc)
        if (boards == ("yok",)) != (gt.shape[0] == 0):
            raise DatasetError(f"{im.name}: board 'yok' must have an empty label file and vice versa")
        out.append(Sample(im, lab_dir / f"{im.stem}.txt", session, boards, gt))
    if not any(s.gt.shape[0] for s in out):
        raise DatasetError("test set has no ground-truth boxes")
    return out


def subset_indices(samples: Sequence[Sample], name: str) -> List[int]:
    return [i for i, s in enumerate(samples) if s.subset == name]
