"""ADR-0030 archived diagnostics (information only; never part of the pre-registered verdict, never the test split).

Two sub-commands, so numbers quoted in the ADR-0030 README can be reproduced from the repo:

* ``acrms``  why NO_FAULT4 IMU 1 has no idle windows: accel/gyro AC RMS (the deployed idle-gate quantities,
             ``preprocessing.ac_rms``) of every valid window in the first ``--seconds`` of the first contiguous
             segment (the aircraft is on the ground there), per IMU, against the gate in model/manifest.json.
* ``cost``   CPU cost of ``ConsistencyMonitor.update`` per idle window on the B1 board CSV windows, repeated
             ``--repeat`` times (one fresh monitor per pass). Run this in the ARM64 container for the ARM64 figure.

python -m training.consistency_diag acrms --out benchmarks/dogrulama_2026-12-16/tutarlilik/tani_imu_acrms.json
python -m training.consistency_diag cost --repeat 3 --label "..." --out <file>.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.health import ConsistencyMonitor  # noqa: E402
from tiny_aero.preprocessing import ValidatorConfig, ac_rms, is_idle, validate_window  # noqa: E402


def _pct(v):
    v = np.asarray(v, dtype=np.float64)
    if not len(v):
        return None
    return {"n": int(len(v)), "min": float(v.min()), "p10": float(np.percentile(v, 10)),
            "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(v.max())}


def cmd_acrms(a) -> dict:
    from training.consistency_eval import FS, STRIDE, W, idle_gate, load_full_recording

    gate = idle_gate()
    vcfg = ValidatorConfig(sample_rate_hz=FS)
    out = {"what": "accel/gyro AC RMS per valid window, first contiguous segment, first %.0f s" % a.seconds,
           "flight": a.flight, "gate": gate, "imus": {}}
    for imu in (0, 1, 2):
        segs = load_full_recording(a.flight, imu)
        if not segs:
            continue
        t, x, _ = segs[0]
        acc, gyr, n_idle = [], [], 0
        for s in range(0, len(x) - W + 1, STRIDE):
            tw, xw = t[s:s + W], x[s:s + W]
            if tw[-1] - t[0] > a.seconds:
                break
            if not validate_window(tw, xw, vcfg).ok:
                continue
            ar, gr = ac_rms(xw)
            acc.append(float(ar))
            gyr.append(float(gr))
            n_idle += bool(is_idle(xw, gate))
        out["imus"][f"IMU{imu}"] = {"segment_start_s": float(t[0]), "acc_ac_rms": _pct(acc),
                                    "gyro_ac_rms": _pct(gyr), "idle_windows": n_idle,
                                    "acc_above_gate": int(sum(v >= gate["acc_ac_rms"] for v in acc)),
                                    "gyro_above_gate": int(sum(v >= gate["gyro_ac_rms"] for v in gyr))}
    return out


def cmd_cost(a) -> dict:
    from training.consistency_eval import STRIDE, W, board_csv, idle_gate

    gate = idle_gate()
    (t, x, _), = board_csv()
    vcfg = ValidatorConfig(sample_rate_hz=375.0)
    wins = []
    for s in range(0, len(x) - W + 1, STRIDE):
        tw, xw = t[s:s + W], x[s:s + W]
        rep = validate_window(tw, xw, vcfg)
        wins.append((float(tw[-1]), xw, rep.ok, bool(rep.ok and is_idle(xw, gate))))
    us = []
    for _ in range(a.repeat):
        cm = ConsistencyMonitor()
        for te, xw, ok, idle in wins:
            t0 = time.perf_counter_ns()
            cm.update(te, xw, valid=ok, idle=idle)
            if ok and idle:
                us.append((time.perf_counter_ns() - t0) / 1e3)
    tm = np.asarray(us)
    return {"what": "ConsistencyMonitor.update per idle window, B1 board CSV windows x%d" % a.repeat,
            "label": a.label, "machine": platform.machine(), "python": platform.python_version(),
            "numpy": np.__version__, "n": int(len(tm)), "mean_us": float(tm.mean()),
            "p50_us": float(np.median(tm)), "p95_us": float(np.percentile(tm, 95)),
            "p99_us": float(np.percentile(tm, 99))}


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("acrms")
    p1.add_argument("--flight", default="NO_FAULT4")
    p1.add_argument("--seconds", type=float, default=20.0)
    p1.add_argument("--out", required=True)
    p2 = sub.add_parser("cost")
    p2.add_argument("--repeat", type=int, default=3)
    p2.add_argument("--label", default="")
    p2.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "acrms" and a.flight not in ("NO_FAULT4", "FAULT_M3_5", "FAULT_M3_10"):
        raise SystemExit("only validation flights (ADR-0030 V1/V2); the test split is never read")
    res = cmd_acrms(a) if a.cmd == "acrms" else cmd_cost(a)
    Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
