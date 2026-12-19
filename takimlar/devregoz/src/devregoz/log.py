"""One log line format for every tool:

    2026-12-19T14:03:22.123+03:00 INFO module event key=value ...

Lines go to stderr and optionally to one file. `grep ' ERROR '` matches errors only.
Never log secrets, tokens or personal paths; such logs stay in devregoz-private/.
"""
from __future__ import annotations

import datetime as _dt
import sys
from pathlib import Path
from typing import Optional, TextIO

LEVELS = {"DEBUG": 10, "INFO": 20, "WARN": 30, "ERROR": 40}
_state: dict = {"level": 20, "file": None}


def setup(level: str = "INFO", file: Optional[Path] = None) -> None:
    """Configure level and log file; closes a previously opened file."""
    name = level.upper()
    if name not in LEVELS:
        raise ValueError(f"log level must be one of {sorted(LEVELS)}, got {level!r}")
    _state["level"] = LEVELS[name]
    old: Optional[TextIO] = _state["file"]
    if old is not None:
        old.close()
        _state["file"] = None
    if file is not None:
        Path(file).parent.mkdir(parents=True, exist_ok=True)
        _state["file"] = open(file, "a", encoding="utf-8")


def close() -> None:
    f: Optional[TextIO] = _state["file"]
    if f is not None:
        f.close()
        _state["file"] = None


def _fmt(v) -> str:
    s = str(v)
    return f'"{s}"' if (" " in s or s == "") else s


def log(level: str, module: str, event: str = "", **kv) -> None:
    if LEVELS[level] < _state["level"]:
        return
    ts = _dt.datetime.now().astimezone().isoformat(timespec="milliseconds")
    parts = [ts, level, module] + ([_fmt(event)] if event else []) + [f"{k}={_fmt(v)}" for k, v in kv.items()]
    line = " ".join(parts)
    print(line, file=sys.stderr, flush=True)
    f: Optional[TextIO] = _state["file"]
    if f is not None:
        f.write(line + "\n")
        f.flush()


def debug(module: str, event: str = "", **kv) -> None:
    log("DEBUG", module, event, **kv)


def info(module: str, event: str = "", **kv) -> None:
    log("INFO", module, event, **kv)


def warn(module: str, event: str = "", **kv) -> None:
    log("WARN", module, event, **kv)


def error(module: str, event: str = "", **kv) -> None:
    log("ERROR", module, event, **kv)
