import sys
from pathlib import Path

TAKIM = Path(__file__).resolve().parents[2]
for p in (TAKIM / "src", TAKIM / "training"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
