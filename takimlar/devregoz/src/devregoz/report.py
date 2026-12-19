"""sonuc.json writer, using the same acceptance rules as olcum/calistir.py `sonucu_dogrula`.

- metrik_adi: non-blank str; metrik_degeri: finite number (else ReportError, exit 5).
- Optional fields and ek_metrikler: None is omitted silently; NaN/inf/bool omitted with WARN.
- Atomic write: temp file in the same folder + os.replace.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Dict, Optional

from . import log

OPTIONAL = ("fps", "gecikme_ort_ms", "gecikme_p95_ms", "ornek_sayisi")


class ReportError(ValueError):
    pass


def is_finite_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def build(metric_name: str, metric_value, optional: Dict[str, Optional[float]],
          extra: Dict[str, Optional[float]]) -> dict:
    if not isinstance(metric_name, str) or not metric_name.strip():
        raise ReportError("metrik_adi must be a non-blank string")
    if not is_finite_number(metric_value):
        raise ReportError(f"metrik_degeri is not a finite number: {metric_value!r}")
    out: dict = {"metrik_adi": metric_name, "metrik_degeri": float(metric_value)}
    for k in OPTIONAL:
        v = optional.get(k)
        if v is None:
            continue
        if is_finite_number(v):
            out[k] = int(v) if k == "ornek_sayisi" else float(v)
        else:
            log.warn("report", "field_skipped", field=k, value=v)
    extras = {}
    for k, v in sorted(extra.items()):
        if is_finite_number(v):
            extras[str(k)] = float(v)
        elif v is not None:
            log.warn("report", "extra_skipped", field=k, value=v)
    if extras:
        out["ek_metrikler"] = extras
    return out


def write_atomic(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
