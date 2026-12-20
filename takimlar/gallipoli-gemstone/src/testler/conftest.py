"""pytest ayarları: takım klasörünü içe aktarma yoluna ekler."""

from __future__ import annotations

import sys
from pathlib import Path

TAKIM_DIZINI = Path(__file__).resolve().parents[2]
if str(TAKIM_DIZINI) not in sys.path:
    sys.path.insert(0, str(TAKIM_DIZINI))
