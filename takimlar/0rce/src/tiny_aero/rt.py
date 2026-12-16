"""Opt-in real-time settings for the live command (ADR-0031): CPU affinity, SCHED_FIFO, resource sampling.

Nothing here runs unless ``live`` is given ``--cpu-affinity``, ``--rt-priority``, ``--latency-stats`` or
``--resource-interval``. A setting that cannot be applied (no permission, platform without ``sched_*``, e.g.
macOS) never stops the run: the reason is returned, printed and written to the log (``applied: false``).
"""

from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Optional


def parse_cpu_list(text: str) -> List[int]:
    """"3", "2,3", "0-2", "0-1,3" -> sorted unique CPU numbers. ValueError on anything else."""
    cpus: set = set()
    if not text or not text.strip():
        raise ValueError("empty CPU list")
    for part in text.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"empty item in CPU list {text!r}")
        if "-" in part:
            lo_s, _, hi_s = part.partition("-")
            if not (lo_s.isdigit() and hi_s.isdigit()):
                raise ValueError(f"invalid CPU range {part!r}")
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"invalid CPU range {part!r} (start > end)")
            cpus.update(range(lo, hi + 1))
        else:
            if not part.isdigit():
                raise ValueError(f"invalid CPU number {part!r}")
            cpus.add(int(part))
    return sorted(cpus)


def _reason(exc: BaseException) -> str:
    if isinstance(exc, PermissionError):
        return f"permission denied ({exc.strerror or exc}); needs root or CAP_SYS_NICE"
    return f"{type(exc).__name__}: {exc}"


def apply_cpu_affinity(cpus: List[int]) -> Dict[str, object]:
    """Pin the calling thread (threads created later inherit it) to ``cpus``. Never raises."""
    out: Dict[str, object] = {"requested": list(cpus), "applied": False, "effective": None, "error": None}
    setter = getattr(os, "sched_setaffinity", None)
    getter = getattr(os, "sched_getaffinity", None)
    if setter is None:
        out["error"] = f"unsupported on this platform ({sys.platform}: no os.sched_setaffinity)"
        return out
    try:
        setter(0, set(cpus))
    except (OSError, ValueError, OverflowError) as exc:  # EPERM, EINVAL (CPU not present / not allowed)
        out["error"] = _reason(exc)
    else:
        out["applied"] = True
    if getter is not None:
        try:
            out["effective"] = sorted(getter(0))
        except OSError:
            pass
    return out


def apply_rt_priority(priority: int) -> Dict[str, object]:
    """SCHED_FIFO with ``priority`` for the calling thread (threads created later inherit it). Never raises."""
    out: Dict[str, object] = {"requested": int(priority), "policy": "SCHED_FIFO", "applied": False,
                              "effective_policy": None, "effective_priority": None, "error": None}
    setter = getattr(os, "sched_setscheduler", None)
    fifo = getattr(os, "SCHED_FIFO", None)
    param = getattr(os, "sched_param", None)
    if setter is None or fifo is None or param is None:
        out["error"] = f"unsupported on this platform ({sys.platform}: no os.sched_setscheduler / SCHED_FIFO)"
        return out
    try:
        setter(0, fifo, param(int(priority)))
    except (OSError, ValueError, OverflowError) as exc:
        out["error"] = _reason(exc)
    else:
        out["applied"] = True
    get_pol, get_param = getattr(os, "sched_getscheduler", None), getattr(os, "sched_getparam", None)
    if get_pol is not None and get_param is not None:
        try:
            pol = get_pol(0)
            names = {getattr(os, n): n for n in ("SCHED_OTHER", "SCHED_FIFO", "SCHED_RR", "SCHED_BATCH", "SCHED_IDLE")
                     if hasattr(os, n)}
            out["effective_policy"] = names.get(pol, str(pol))
            out["effective_priority"] = int(get_param(0).sched_priority)
        except (AttributeError, OSError):
            pass
    return out


def apply_rt_settings(cpu_affinity: Optional[List[int]], rt_priority: Optional[int]) -> Dict[str, object]:
    """Apply what was asked (affinity first, then the scheduling class). Returns the record for the log."""
    out: Dict[str, object] = {"cpu_affinity": None, "rt_priority": None}
    if cpu_affinity is not None:
        out["cpu_affinity"] = apply_cpu_affinity(cpu_affinity)
    if rt_priority is not None:
        out["rt_priority"] = apply_rt_priority(rt_priority)
    return out


def describe(settings: Dict[str, object]) -> List[str]:
    """One console line per requested setting (applied or why not)."""
    lines = []
    aff = settings.get("cpu_affinity")
    if isinstance(aff, dict):
        if aff["applied"]:
            lines.append(f"[tiny-aero] CPU affinity: {aff['effective']} (requested {aff['requested']})")
        else:
            lines.append(f"[tiny-aero] WARNING: CPU affinity {aff['requested']} NOT applied: {aff['error']}; "
                         "continuing without (recorded in the log)")
    rt = settings.get("rt_priority")
    if isinstance(rt, dict):
        if rt["applied"]:
            lines.append(f"[tiny-aero] scheduling: {rt['effective_policy']} priority {rt['effective_priority']}")
        else:
            lines.append(f"[tiny-aero] WARNING: SCHED_FIFO priority {rt['requested']} NOT applied: {rt['error']}; "
                         "continuing without (recorded in the log)")
    return lines


def _rss_mb() -> Optional[float]:
    """Current resident set size (Linux /proc), None elsewhere (peak RSS stays in the summary)."""
    try:
        with open("/proc/self/statm", "rb") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def _system_cpu_times() -> Optional[tuple]:
    """(busy, total) jiffies from /proc/stat, None off Linux."""
    try:
        with open("/proc/stat", "rb") as f:
            first = f.readline().split()
        vals = [int(v) for v in first[1:]]
    except (OSError, ValueError):
        return None
    if len(vals) < 4:
        return None
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)  # idle + iowait
    total = sum(vals[:8])  # guest time is already inside user/nice
    return total - idle, total


class ResourceSampler:
    """Periodic 'resource' record: process CPU % (all threads), current RSS, system CPU %, load average.

    CPU % is over the interval since the previous sample (100 % = one core fully busy). Fields that cannot be
    read on this platform are None."""

    def __init__(self, interval_s: float, clock=time.monotonic):
        self.interval_s = float(interval_s)
        self._clock = clock
        self._t = clock()
        self._cpu = self._proc_cpu()
        self._sys = _system_cpu_times()

    @staticmethod
    def _proc_cpu() -> float:
        t = os.times()
        return t.user + t.system

    def due(self, now: Optional[float] = None) -> bool:
        return ((self._clock() if now is None else now) - self._t) >= self.interval_s

    def sample(self) -> Dict[str, object]:
        now = self._clock()
        cpu = self._proc_cpu()
        sys_t = _system_cpu_times()
        dt = now - self._t
        rec: Dict[str, object] = {"t_mono": now, "interval_s": round(dt, 3),
                                  "proc_cpu_pct": round(100.0 * (cpu - self._cpu) / dt, 1) if dt > 0 else None,
                                  "rss_mb": _rss_mb(), "sys_cpu_pct": None, "loadavg": None,
                                  "threads": None}
        if sys_t is not None and self._sys is not None and sys_t[1] > self._sys[1]:
            rec["sys_cpu_pct"] = round(100.0 * (sys_t[0] - self._sys[0]) / (sys_t[1] - self._sys[1]), 1)
        try:
            rec["loadavg"] = [round(v, 2) for v in os.getloadavg()]
        except (OSError, AttributeError):
            pass
        try:
            rec["threads"] = len(os.listdir("/proc/self/task"))
        except OSError:
            pass
        self._t, self._cpu, self._sys = now, cpu, sys_t
        return rec
