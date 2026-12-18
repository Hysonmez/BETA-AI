"""Data helpers shared by the PC scripts (no torch import here)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

TEAM_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM_DIR / "src"))

from gosterogret import Config  # noqa: E402
from gosterogret.features import preprocess  # noqa: E402,F401  (same preprocessing as the board)

# Source: github.com/amazon-science/spot-diff README and utils/prepare_data.py (checked 2026-12-10)
VISA_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
VISA_SPLIT_URL = "https://raw.githubusercontent.com/amazon-science/spot-diff/main/split_csv/1cls.csv"
VISA_CATEGORIES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2",
                   "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum")
DEFAULT_HOLDOUT = ("candle", "cashew", "pcb4")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def read_visa_split(visa_root: Path, split_csv: Path):
    """Rows of 1cls.csv: dict(object, split, label(0/1), path). Paths are relative to the VisA root."""
    rows = []
    with open(split_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("image"):
                continue
            p = visa_root / r["image"]
            if not p.is_file():
                raise FileNotFoundError(f"{p} listed in {split_csv} is missing; check --visa-root")
            rows.append({"object": r["object"], "split": r["split"],
                         "label": 0 if r["label"] == "normal" else 1, "path": str(p)})
    return rows


def list_images(folder: Path):
    return sorted(str(p) for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXT)


def load_splits(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def imread(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    return img


def default_cfg() -> Config:
    return Config()
