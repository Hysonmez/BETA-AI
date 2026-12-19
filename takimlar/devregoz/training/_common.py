"""Helpers shared by training/*.py. Adds ../src to sys.path so the same contracts are reused."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

TEAM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM_ROOT / "src"))

from devregoz import dataset  # noqa: E402
from devregoz.manifest import CLASSES  # noqa: E402

__all__ = ["CLASSES", "TEAM_ROOT", "dataset", "sha256_bytes", "dhash", "hamming", "fail"]


def sha256_bytes(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dhash(path: Path, size: int = 8) -> int:
    """64-bit difference hash of a grayscale thumbnail; near-duplicates have small Hamming distance."""
    import cv2

    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise SystemExit(f"HATA: okunamayan görüntü {path}")
    small = cv2.resize(im, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def fail(msg: str, code: int = 1) -> None:
    print(f"HATA: {msg}", file=sys.stderr)
    raise SystemExit(code)
