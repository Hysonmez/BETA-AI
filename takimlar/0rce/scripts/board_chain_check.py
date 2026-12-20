"""Helpers of scripts/board_chain_check.sh (ADR-0023 board check). Standard library + tiny_aero only (no scipy).

python3 scripts/board_chain_check.py cpu --out cpu.json -- <command ...>
    run a command, write its process CPU (user + system of the child, rusage) over wall time; exit = its exit code
python3 scripts/board_chain_check.py step --chain ardupilot-1125 --out step.json [--seconds 10] [--hz 2]
    self-test square wave on the live sensor through a chain (FIFO mode), 10-90 % rise time per edge and axis
    against the analytic response of the chain model; "whole chain, including the self-test actuator"
python3 scripts/board_chain_check.py verdict <out dir> [--candidate ardupilot-1125] [--quick] [--min-rest-s 600]
    apply the pre-registered board rule of ADR-0023 to the files of a session -> karar.json (exit 0 pass, 3 fail);
    a --quick (rehearsal) session or a candidate rest run shorter than --min-rest-s never passes

With TINY_AERO_DRY_RUN=1 the sensor is the simulator (source id "dryrun-sim:..."); a verdict on such files is
always "not a board measurement".
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parents[1]
if str(HERE / "src") not in sys.path:
    sys.path.insert(0, str(HERE / "src"))

AXES = ("ax", "ay", "az", "gx", "gy", "gz")
CHIP_RATE = 1125.0
# ADR-0023 rule 2 (board), fixed before any board run
RATE_TOL = 0.01
MIN_IDLE_SHARE = 0.99
MAX_CPU_EXTRA_POINTS = 10.0
MIN_REST_S = 600.0  # pre-registered length of the candidate rest run
REST_LEN_TOL = 0.01  # the run is commanded with --seconds 600; its measured wall time may fall short by <= 1 %
DRY_PREFIX = "dryrun-sim:"


# --------------------------------------------------------------------------------------------- cpu
def cmd_cpu(a) -> int:
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.monotonic()
    rc = subprocess.call(a.command)
    wall = time.monotonic() - t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    user, system = after.ru_utime - before.ru_utime, after.ru_stime - before.ru_stime
    out = {"exit_code": rc, "wall_s": round(wall, 3), "user_s": round(user, 3), "system_s": round(system, 3),
           "cpu_percent_of_one_core": round(100.0 * (user + system) / wall, 2) if wall > 0 else None,
           "max_rss_mb": round(after.ru_maxrss / 1024.0, 1), "note": "child process user+system over wall time"}
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))
    return rc


# --------------------------------------------------------------------------------------------- analytic model
def _biquad(fc: float, fs: float):
    from tiny_aero.sensors.chain import butter2_lowpass

    return butter2_lowpass(min(fc, 0.99 * fs / 2), fs)


def _filt(ba, xs: Sequence[float]) -> List[float]:
    (b0, b1, b2), (_, a1, a2) = ba
    z1 = z2 = 0.0
    out = []
    for x in xs:
        y = b0 * x + z1
        z1 = b1 * x - a1 * y + z2
        z2 = b2 * x - a2 * y
        out.append(y)
    return out


def _rise(ys: Sequence[float], dt: float, t_first: float = 0.0):
    """(10-90 % rise time, time to 50 %) of a 0 -> 1 step sampled every dt (first sample at t_first)."""
    def cross(level):
        for i in range(1, len(ys)):
            if ys[i - 1] < level <= ys[i]:
                return t_first + (i - 1 + (level - ys[i - 1]) / (ys[i] - ys[i - 1])) * dt
        return None

    t10, t50, t90 = cross(0.1), cross(0.5), cross(0.9)
    if t10 is None or t90 is None:
        return None, t50
    return t90 - t10, t50


def chain_model(chain: str):
    """Chip DLPF bandwidths (datasheet 3 dB, 2nd-order Butterworth approximation) + software part of a chain."""
    from tiny_aero.sensors.chain import CHAIN_SPECS

    acc_bw = (246.0, 246.0, 111.4, 50.4, 23.9, 11.5, 5.7, 473.0)
    gyr_bw = (196.6, 151.8, 119.5, 51.2, 23.9, 11.6, 5.7, 361.4)
    if chain == "dlpf":
        return {"chip_bw": (23.9, 51.2), "chip_out_hz": 375.0, "software": None, "decimation": 1}
    sp = CHAIN_SPECS[chain]
    return {"chip_bw": (acc_bw[sp.accel_dlpf], gyr_bw[sp.gyro_dlpf]), "chip_out_hz": sp.chip_rate_hz,
            "software": (sp.accel_hz, sp.gyro_hz), "decimation": sp.decimation}


def analytic_rise(chain: str) -> Dict[str, Dict[str, Optional[float]]]:
    """10-90 % rise time (ms) of the chain model for an ideal step, averaged over the 3 sampling phases of the
    1125 Hz chip clock relative to the 375 Hz output. The self-test actuator itself is not modelled."""
    m = chain_model(chain)
    out = {}
    n = 1125  # 1 s at 1125 Hz, step at sample 0
    for k, axis in enumerate(("accel", "gyro")):
        chip = _filt(_biquad(m["chip_bw"][k], CHIP_RATE), [1.0] * n)
        rises, t50s = [], []
        for phase in range(3):
            if m["chip_out_hz"] == CHIP_RATE:  # 1125 Hz chip output, software at 1125 Hz, keep 1 of 3
                y = _filt(_biquad(m["software"][k], CHIP_RATE), chip)
                y, dt, t0 = y[phase::3], 3 / CHIP_RATE, phase / CHIP_RATE
            else:  # chip decimates to 375 Hz; software (if any) at 375 Hz
                y, dt, t0 = chip[phase::3], 3 / CHIP_RATE, phase / CHIP_RATE
                if m["software"] is not None:
                    y = _filt(_biquad(m["software"][k], 375.0), y)
            r, t50 = _rise([0.0] + list(y), dt, t0 - dt)
            rises.append(r)
            t50s.append(t50)
        out[axis] = {"rise_10_90_ms": round(1000 * sum(rises) / 3, 2),
                     "t50_ms": round(1000 * sum(t50s) / 3, 2)}
    return out


# --------------------------------------------------------------------------------------------- step response
def analyse_edges(samples, settle_s: float = 0.15, end_s: float = 0.24, pre_s: float = 0.05):
    """samples: [(t, [6 values], stimulus 0/1)]. Per label edge and axis: normalised response, 10-90 % rise time
    and time to 50 % from the edge (the first sample carrying the new label). Edges closer than end_s are skipped."""
    edges = [i for i in range(1, len(samples)) if samples[i][2] != samples[i - 1][2]]
    res = []
    for e in edges:
        te = samples[e][0]
        pre = [s for s in samples[:e] if te - pre_s <= s[0] < te]
        post = [s for s in samples[e:] if s[0] < te + end_s]
        if len(pre) < 5 or not post or post[-1][0] < te + 0.9 * end_s:
            continue
        if any(s[2] != samples[e][2] for s in post):
            continue  # another edge inside the analysis window
        row = {"t": te, "rising": bool(samples[e][2])}
        for ax in range(6):
            base = sum(s[1][ax] for s in pre) / len(pre)
            fin = [s[1][ax] for s in post if s[0] >= te + settle_s]
            if not fin:
                continue
            final = sum(fin) / len(fin)
            amp = final - base
            if abs(amp) < 1e-9:
                continue
            ys = [(s[1][ax] - base) / amp for s in post]
            dt = (post[-1][0] - post[0][0]) / max(1, len(post) - 1)
            r, t50 = _rise([0.0] + ys, dt, (post[0][0] - te) - dt)
            row[AXES[ax]] = {"step": amp, "rise_10_90_ms": None if r is None else round(1000 * r, 2),
                             "t50_ms": None if t50 is None else round(1000 * t50, 2)}
        res.append(row)
    return res


def _median(v):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def summarise_edges(rows):
    out = {}
    for ax in AXES:
        r = [row[ax]["rise_10_90_ms"] for row in rows if ax in row]
        t = [row[ax]["t50_ms"] for row in rows if ax in row]
        st = [abs(row[ax]["step"]) for row in rows if ax in row]
        out[ax] = {"edges": len(r), "rise_10_90_ms_median": _median(r), "t50_ms_median": _median(t),
                   "step_abs_median": _median(st)}
    return out


def cmd_step(a) -> int:
    from tiny_aero import cli
    from tiny_aero.stimulus import StimulusControl

    box = {"text": "off"}
    ctl = StimulusControl("/nonexistent", poll_s=0.02, reader=lambda _p: box["text"])
    ns = types.SimpleNamespace(device=a.device, spi_hz=a.spi_hz, imu_read_mode="fifo", sensor_chain=a.chain)
    prov = cli.make_live_source(375.0, ns, stimulus=ctl, selftest_axes="both")
    samples = []
    t_end = None
    with prov:
        t_start = None
        while True:
            s = prov.read()
            if s is None:
                break
            if t_start is None:
                t_start = s.t_mono
            if box["text"] == "off" and s.t_mono - t_start >= a.settle:
                box["text"] = f"square {a.hz:g}"
                t_end = s.t_mono + a.seconds
            samples.append((s.t_mono, s.vector(), int((s.meta or {}).get("stimulus", 0))))
            if t_end is not None and s.t_mono >= t_end:
                break
        stats = dict(getattr(prov, "sensor_stats", prov.stats).as_dict())
        source = prov.source_id
    rows = analyse_edges(samples)
    out = {"chain": a.chain, "source": source, "is_board": not source.startswith(DRY_PREFIX),
           "square_hz": a.hz, "seconds": a.seconds, "samples": len(samples),
           "edges_analysed": len(rows), "measured": summarise_edges(rows),
           "analytic_chain_model": analytic_rise(a.chain), "sensor_stats": stats,
           "label": "whole chain, including the self-test actuator (its own dynamics are unknown); the analytic "
                    "model covers the chip DLPF (2nd-order Butterworth approximation) and the software filter only",
           "edges": rows[:200]}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("chain", "source", "samples", "edges_analysed", "measured",
                                          "analytic_chain_model")}, indent=1))
    return 0 if rows else 3


# --------------------------------------------------------------------------------------------- verdict
def _load(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _log_summary(p: Path):
    """The summary record of a live JSONL log (last one), or None."""
    summ = None
    try:
        with open(p, errors="replace") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if isinstance(d, dict) and d.get("kind") == "summary":
                    summ = d
    except OSError:
        return None
    return summ


def rest_metrics(out_dir: Path, chain: str):
    oz = _load(out_dir / f"rest_{chain}_ozet.json")
    summ = _log_summary(out_dir / f"rest_{chain}.jsonl")
    cpu = _load(out_dir / f"cpu_{chain}.json")
    if oz is None or summ is None:
        return None
    st = summ.get("sensor_stats") or {}
    n = oz.get("pencere") or 0
    return {"source": oz.get("kaynak"), "windows": n, "invalid_windows": summ.get("invalid_windows"),
            "fifo_resets": st.get("fifo_resets"), "read_errors": st.get("read_errors"),
            "dropped": st.get("dropped"), "timestamp_reanchors": st.get("timestamp_reanchors"),
            # not part of the rule (see ADR-0023 "Plandan sapmalar"); reported so they cannot pass unseen
            "startup_flushes": st.get("startup_flushes"),
            "chain_resets": {k[len("chain_resets_"):]: v for k, v in st.items() if k.startswith("chain_resets_")},
            "chain_reanchor_continued": st.get("chain_reanchor_continued"),
            "effective_rate_hz": oz.get("olculen_hiz_hz"),
            "idle_share": oz.get("bosta_orani"), "anomaly_events": (oz.get("olay_durumlari") or {}).get("ANOMALY", 0),
            "cpu_percent": None if cpu is None else cpu.get("cpu_percent_of_one_core"),
            "cpu_wall_s": None if cpu is None else cpu.get("wall_s"),
            "elapsed_s": summ.get("elapsed_s"), "error": summ.get("error")}


def rehearsal_ok(st) -> bool:
    """The exit-0 criterion of scripts/rehearsal_summary.py (ADR-0023 rule 2 names that exit code), applied to its
    summary file: every required self-test segment is detected AND its episode ends after the stimulus is switched
    off, no false device episode at rest, a backend was reported, no run error and no sensor problems."""
    if not isinstance(st, dict):
        return False
    req = [s for s in st.get("segments") or [] if s.get("required")]
    return (bool(req) and all(s.get("device_anomaly_latency_s") is not None
                              and s.get("episode_end_after_off_s") is not None for s in req)
            and st.get("device_false_episodes_at_rest") == 0 and st.get("backend") is not None
            and not st.get("error") and not st.get("sensor_problems"))


def _exit_code(p: Path) -> Optional[int]:
    try:
        return int(p.read_text().strip())
    except (OSError, ValueError):
        return None


def judge(out_dir: Path, candidate: str, quick: bool = False, min_rest_s: float = MIN_REST_S):
    cand = rest_metrics(out_dir, candidate)
    ref = rest_metrics(out_dir, "dlpf")
    st = _load(out_dir / f"selftest_{candidate}_ozet.json")
    st_rc = _exit_code(out_dir / f"selftest_{candidate}_rc.txt")
    checks = {}
    if cand is None:
        return {"candidate": candidate, "pass": False, "quick": quick, "reason": "rest run missing"}, cand, ref
    el = cand["elapsed_s"]
    checks["rest_run_ge_600s"] = el is not None and el >= (1.0 - REST_LEN_TOL) * min_rest_s
    checks["invalid_windows_0"] = cand["invalid_windows"] == 0
    checks["fifo_resets_0_read_errors_0"] = cand["fifo_resets"] == 0 and cand["read_errors"] == 0
    r = cand["effective_rate_hz"]
    checks["rate_375_pm_1pct"] = r is not None and abs(r - 375.0) <= RATE_TOL * 375.0
    checks["idle_share_ge_0_99"] = cand["idle_share"] is not None and cand["idle_share"] >= MIN_IDLE_SHARE
    checks["anomaly_events_0"] = cand["anomaly_events"] == 0
    checks["cpu_le_dlpf_plus_10"] = (ref is not None and cand["cpu_percent"] is not None
                                     and ref.get("cpu_percent") is not None
                                     and cand["cpu_percent"] <= ref["cpu_percent"] + MAX_CPU_EXTRA_POINTS)
    # rehearsal_summary.py exit 0: its own exit code (written by the shell) AND its criterion re-applied here
    checks["selftest_rehearsal_summary_exit_0"] = st_rc == 0 and rehearsal_ok(st)
    is_board = not str(cand.get("source") or "").startswith(DRY_PREFIX)
    v = {"candidate": candidate, "checks": checks, "pass": all(checks.values()) and is_board and not quick,
         "is_board_measurement": is_board, "quick": quick,
         "min_rest_s": min_rest_s, "selftest_rehearsal_summary_exit": st_rc,
         "cpu_method": "process (user + system) / wall time of the whole `live` process, start-up included; "
                       "reference and candidate rest runs have the same commanded length "
                       f"(wall: dlpf {None if ref is None else ref.get('cpu_wall_s')} s, "
                       f"candidate {cand.get('cpu_wall_s')} s)",
         "rule": "docs/adr/0023-ardupilot-sensor-chain.md rule 2; adoption also needs the emulation condition (rule 1)"}
    if quick:
        v["reason"] = "quick rehearsal: durations shorter than pre-registered, never a decision"
    return v, cand, ref


def cmd_verdict(a) -> int:
    out_dir = Path(a.out_dir)
    v, cand, ref = judge(out_dir, a.candidate, quick=a.quick, min_rest_s=a.min_rest_s)
    others = {}
    for c in ("dlpf", "ardupilot-375", "ardupilot-1125"):
        if c != a.candidate:
            m = rest_metrics(out_dir, c)
            if m is not None:
                others[c] = m
    steps = {c: _load(out_dir / f"step_{c}.json") for c in ("dlpf", "ardupilot-375", "ardupilot-1125")}
    res = {"verdict": v, "candidate_rest": cand, "other_rest_runs": others,
           "step_response": {c: None if s is None else {"measured": s.get("measured"),
                                                        "analytic_chain_model": s.get("analytic_chain_model"),
                                                        "edges_analysed": s.get("edges_analysed")}
                             for c, s in steps.items()},
           "note": "board check of ADR-0023; the classifier accuracy on the board is NOT measured (no labelled vibration)"}
    (out_dir / "karar.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(v, indent=1))
    return 0 if v.get("pass") else 3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("cpu")
    p.add_argument("--out", required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_cpu)
    p = sub.add_parser("step")
    p.add_argument("--chain", required=True, choices=("dlpf", "ardupilot-375", "ardupilot-1125"))
    p.add_argument("--out", required=True)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--hz", type=float, default=2.0)
    p.add_argument("--settle", type=float, default=1.0)
    p.add_argument("--device", default="/dev/spidev0.3")
    p.add_argument("--spi-hz", type=int, default=1_000_000)
    p.set_defaults(func=cmd_step)
    p = sub.add_parser("verdict")
    p.add_argument("out_dir")
    p.add_argument("--candidate", default="ardupilot-1125")
    p.add_argument("--quick", action="store_true", help="rehearsal session (short durations): never passes")
    p.add_argument("--min-rest-s", type=float, default=MIN_REST_S)
    p.set_defaults(func=cmd_verdict)
    a = ap.parse_args(argv)
    if a.cmd == "cpu":
        if a.command and a.command[0] == "--":
            a.command = a.command[1:]
        if not a.command:
            ap.error("cpu needs a command after --")
    return int(a.func(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
