"""Own memory, CPU load and SoC temperature from /proc and /sys (Linux). The O1 has no power sensor."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, Optional

PROC_STATUS = Path("/proc/self/status")
THERMAL = Path("/sys/class/thermal")
PERIOD_S = 1.0


class Usage:
    """read() returns the same values until PERIOD_S has passed; a value that cannot be read is None."""

    def __init__(self):
        self.t_s, self.cpu_s = time.monotonic(), time.process_time()
        self.last: Dict[str, Optional[float]] = {"bellek_mb": None, "islemci_yuzde": None, "sicaklik_c": None}

    def read(self) -> Dict[str, Optional[float]]:
        now_s, cpu_s = time.monotonic(), time.process_time()
        if now_s - self.t_s >= PERIOD_S:
            load = 100 * (cpu_s - self.cpu_s) / (now_s - self.t_s) / (os.cpu_count() or 1)
            self.last = {"bellek_mb": memory_mb(), "islemci_yuzde": round(load, 1), "sicaklik_c": temperature_c()}
            self.t_s, self.cpu_s = now_s, cpu_s
        return self.last


def memory_mb(path: Path = PROC_STATUS) -> Optional[float]:
    try:
        line = next(x for x in path.read_text().splitlines() if x.startswith("VmRSS:"))
        return round(int(line.split()[1]) / 1024, 1)
    except (OSError, StopIteration, ValueError, IndexError):
        return None


def temperature_c(root: Path = THERMAL) -> Optional[float]:
    values = []
    for f in root.glob("thermal_zone*/temp"):
        try:
            values.append(int(f.read_text()) / 1000)
        except (OSError, ValueError):
            continue
    return round(max(values), 1) if values else None
