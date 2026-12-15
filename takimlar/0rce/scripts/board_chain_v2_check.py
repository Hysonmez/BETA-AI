"""Helpers of scripts/board_chain_v2_check.sh (ADR-0027 board check of sensor chain v2). Standard library +
tiny_aero only.

python3 scripts/board_chain_v2_check.py prerun --spi-hz 7000000 --drain 8 --seconds 40 --out prerun_7000000_8.json
    sensor-only pre-run of ardupilot-1125 v2 (no model): process CPU over the read loop (start-up excluded), FIFO
    resets / read errors / dropped, output rate, bus_suspect / saturated outputs, mean |a|, FIFO events
python3 scripts/board_chain_v2_check.py choose <out dir>
    apply the pre-registered selection rule to prerun_*.json -> secim.json; last stdout line "<spi_hz> <drain>"
python3 scripts/board_chain_v2_check.py verdict <out dir> [--quick]
    ADR-0023 rule 2 (scripts/board_chain_check.py judge, thresholds unchanged) on the dlpf / ardupilot-1125 v2 runs
    + the ADR-0027 conditions (v2 and the chosen settings visible in the candidate's sensor_stats) -> karar.json
    (exit 0 pass, 3 fail); a --quick (rehearsal) or dry-run session never passes

With TINY_AERO_DRY_RUN=1 the sensor is the simulator (source "dryrun-sim:..."): never a board measurement.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import resource
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parents[1]
if str(HERE / "src") not in sys.path:
    sys.path.insert(0, str(HERE / "src"))

CANDIDATE = "ardupilot-1125"
# ADR-0027 pre-run grid and selection rule, fixed before any measurement
SPI_GRID = (1_000_000, 4_000_000, 7_000_000)
DRAIN_GRID = (8, 12)
RATE_TOL = 0.01
GRAVITY_RANGE = (9.0, 10.6)  # mean |a| in m/s^2 (plausibility of the data at a higher SPI clock)
CPU_TIE_POINTS = 1.0
DRY_PREFIX = "dryrun-sim:"
EVENT_RE = re.compile(r"FIFO event: (\{.*\})\s*$")


def _bcc():
    """scripts/board_chain_check.py as a module (ADR-0023 rule 2 lives there, unchanged)."""
    p = Path(__file__).resolve().parent / "board_chain_check.py"
    spec = importlib.util.spec_from_file_location("board_chain_check", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------------------------- pre-run
def cmd_prerun(a) -> int:
    from tiny_aero import cli

    os.environ["TINY_AERO_CHAIN_IMPL"] = "v2"
    os.environ["TINY_AERO_FIFO_DRAIN_SAMPLES"] = str(a.drain)
    os.environ.setdefault("TINY_AERO_FIFO_EVENT_LOG", "1")
    ns = types.SimpleNamespace(device=a.device, spi_hz=a.spi_hz, imu_read_mode="fifo", sensor_chain=CANDIDATE)
    prov = cli.make_live_source(375.0, ns)
    n = bus = sat = 0
    norm_sum = 0.0
    t_first = t_last = None
    with prov:
        first = prov.read()  # opened and running: measure from here (start-up excluded)
        r0 = resource.getrusage(resource.RUSAGE_SELF)
        w0 = time.monotonic()
        s = first
        while s is not None:
            n += 1
            m = s.meta or {}
            bus += 1 if m.get("bus_suspect") else 0
            sat += 1 if m.get("saturated") else 0
            norm_sum += math.sqrt(s.ax * s.ax + s.ay * s.ay + s.az * s.az)
            t_first = s.t_mono if t_first is None else t_first
            t_last = s.t_mono
            if time.monotonic() - w0 >= a.seconds:
                break
            s = prov.read()
        wall = time.monotonic() - w0
        r1 = resource.getrusage(resource.RUSAGE_SELF)
        stats = prov.sensor_stats.as_dict()
        events = list(getattr(prov.inner, "fifo_events", []))
        source = prov.source_id
    user, system = r1.ru_utime - r0.ru_utime, r1.ru_stime - r0.ru_stime
    rate = (n - 1) / (t_last - t_first) if n > 1 and t_last > t_first else None
    out = {"spi_hz": a.spi_hz, "drain": a.drain, "chain": CANDIDATE, "impl": "v2", "source": source,
           "is_board": not source.startswith(DRY_PREFIX), "seconds": a.seconds, "wall_s": round(wall, 3),
           "user_s": round(user, 3), "system_s": round(system, 3),
           "cpu_percent_of_one_core": round(100.0 * (user + system) / wall, 2) if wall > 0 else None,
           "outputs": n, "output_rate_hz": rate, "bus_suspect_outputs": bus, "saturated_outputs": sat,
           "mean_abs_accel_ms2": norm_sum / n if n else None, "sensor_stats": stats, "fifo_events": events[:200],
           "note": "sensor + chain only (no model); CPU = this process (user + system) over the read loop"}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("spi_hz", "drain", "cpu_percent_of_one_core", "outputs", "output_rate_hz",
                                          "mean_abs_accel_ms2", "bus_suspect_outputs", "saturated_outputs")}))
    print(f"   sensör {json.dumps({k: stats.get(k) for k in ('fifo_resets', 'read_errors', 'dropped')})}")
    return 0


def prerun_clean(r: Dict) -> bool:
    st = r.get("sensor_stats") or {}
    rate, g = r.get("output_rate_hz"), r.get("mean_abs_accel_ms2")
    return (st.get("fifo_resets") == 0 and st.get("read_errors") == 0 and st.get("dropped") == 0
            and rate is not None and abs(rate - 375.0) <= RATE_TOL * 375.0
            and r.get("bus_suspect_outputs") == 0 and r.get("saturated_outputs") == 0
            and g is not None and GRAVITY_RANGE[0] <= g <= GRAVITY_RANGE[1])


def choose(results: List[Dict]) -> Dict:
    """ADR-0027 selection rule. Clean settings: lowest CPU; settings within CPU_TIE_POINTS of that minimum are tied
    and the tie goes to the lower SPI clock, then to drain 8. No clean setting: fewest (resets + read errors +
    bus_suspect), then lowest CPU."""
    rows = [r for r in results if r.get("cpu_percent_of_one_core") is not None]
    grid = grid_status(results)
    if not rows:
        return {"spi_hz": None, "drain": None, "clean": False, "reason": "no pre-run result", **grid}
    clean = [r for r in rows if prerun_clean(r)]
    if clean:
        best = min(r["cpu_percent_of_one_core"] for r in clean)
        tied = [r for r in clean if r["cpu_percent_of_one_core"] <= best + CPU_TIE_POINTS]
        pick = min(tied, key=lambda r: (r["spi_hz"], 0 if r["drain"] == 8 else 1, r["drain"]))
        reason = (f"clean settings {len(clean)}/{len(rows)}; lowest CPU {best} %; {len(tied)} within "
                  f"{CPU_TIE_POINTS} point(s): lower SPI clock, then drain 8")
    else:
        def bad(r):
            st = r.get("sensor_stats") or {}
            return (st.get("fifo_resets") or 0) + (st.get("read_errors") or 0) + (r.get("bus_suspect_outputs") or 0)
        pick = min(rows, key=lambda r: (bad(r), r["cpu_percent_of_one_core"]))
        reason = "no clean setting: fewest (resets + read errors + bus_suspect), then lowest CPU"
    return {"spi_hz": pick["spi_hz"], "drain": pick["drain"], "clean": bool(clean),
            "cpu_percent_of_one_core": pick["cpu_percent_of_one_core"], "reason": reason,
            "table": [{"spi_hz": r["spi_hz"], "drain": r["drain"], "clean": prerun_clean(r),
                       "cpu_percent_of_one_core": r["cpu_percent_of_one_core"],
                       "fifo_resets": (r.get("sensor_stats") or {}).get("fifo_resets"),
                       "read_errors": (r.get("sensor_stats") or {}).get("read_errors"),
                       "dropped": (r.get("sensor_stats") or {}).get("dropped"),
                       "output_rate_hz": r.get("output_rate_hz"), "mean_abs_accel_ms2": r.get("mean_abs_accel_ms2"),
                       "bus_suspect_outputs": r.get("bus_suspect_outputs"),
                       "saturated_outputs": r.get("saturated_outputs")} for r in rows],
            "rule": "docs/adr/0027-sensor-chain-v2.md, Kart protokolü A", **grid}


def grid_status(results: List[Dict]) -> Dict:
    """Which points of the pre-registered SPI x drain grid have a usable pre-run result. A point whose pre-run
    crashed (no prerun_*.json) or has no CPU figure is listed as missing; it can never be chosen, i.e. it counts as
    not clean. Information only: the selection rule itself is unchanged."""
    have = {(r.get("spi_hz"), r.get("drain")) for r in results if r.get("cpu_percent_of_one_core") is not None}
    missing = [{"spi_hz": s, "drain": d} for s in SPI_GRID for d in DRAIN_GRID if (s, d) not in have]
    return {"grid_points": len(SPI_GRID) * len(DRAIN_GRID), "grid_missing": missing,
            "prerun_grid_complete": not missing}


def cmd_choose(a) -> int:
    d = Path(a.out_dir)
    res = []
    for p in sorted(d.glob("prerun_*.json")):
        try:
            res.append(json.loads(p.read_text()))
        except (OSError, ValueError):
            continue
    c = choose(res)
    (d / "secim.json").write_text(json.dumps(c, indent=1) + "\n")
    print(json.dumps({k: c[k] for k in ("spi_hz", "drain", "clean", "reason", "prerun_grid_complete")}))
    if c["grid_missing"]:
        print(f"   UYARI: ön koşu ızgarası eksik (çöken / sonuçsuz ayarlar temiz sayılmadı): {json.dumps(c['grid_missing'])}")
    if c["spi_hz"] is None:
        return 3
    print(f"{c['spi_hz']} {c['drain']}")
    return 0


# --------------------------------------------------------------------------------------------- verdict
def fifo_events_of(path: Path) -> Dict:
    """Count the "[tiny-aero] FIFO event:" lines of a console file by kind / reason; time since the previous
    drain (ms) of each reset and read error."""
    counts: Dict[str, int] = {}
    since: List[Optional[float]] = []
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return {"file": path.name, "missing": True}
    for ln in lines:
        m = EVENT_RE.search(ln)
        if not m:
            continue
        try:
            ev = json.loads(m.group(1))
        except ValueError:
            continue
        key = ev.get("kind", "?") + (f":{ev['reason']}" if ev.get("reason") else "")
        counts[key] = counts.get(key, 0) + 1
        if ev.get("kind") in ("fifo_reset", "read_error"):
            since.append(ev.get("since_prev_drain_ms"))
    return {"file": path.name, "counts": counts, "since_prev_drain_ms": since[:100]}


def judge_v2(out_dir: Path, quick: bool = False):
    bcc = _bcc()
    v, cand, ref = bcc.judge(out_dir, CANDIDATE, quick=quick)
    sel = bcc._load(out_dir / "secim.json") or {}
    summ = bcc._log_summary(out_dir / f"rest_{CANDIDATE}.jsonl") or {}
    st = summ.get("sensor_stats") or {}
    extra = {"candidate_is_v2": st.get("chain_impl_v2") == 1 and st.get("fifo_fast") == 1,
             "candidate_uses_chosen_settings": (sel.get("spi_hz") is not None and st.get("spi_hz") == sel.get("spi_hz")
                                                and st.get("fifo_drain_samples") == sel.get("drain"))}
    v = dict(v)
    v["checks_adr0027"] = extra
    v["pass"] = bool(v.get("pass")) and all(extra.values())
    v["rule"] = ("docs/adr/0027-sensor-chain-v2.md (ADR-0023 rule 2 unchanged, via board_chain_check.judge) "
                 "+ v2 / chosen settings visible in sensor_stats")
    return v, cand, ref, sel


def cmd_verdict(a) -> int:
    out_dir = Path(a.out_dir)
    v, cand, ref, sel = judge_v2(out_dir, quick=a.quick)
    events = {p.stem: fifo_events_of(p) for p in sorted(out_dir.glob("*_konsol.txt"))}
    res = {"verdict": v, "candidate_rest": cand, "reference_rest_dlpf": ref, "prerun_choice": sel,
           # information only, outside the pass rule (the pre-registration does not make it a condition)
           "prerun_grid_complete": sel.get("prerun_grid_complete"), "prerun_grid_missing": sel.get("grid_missing"),
           "fifo_events": events,
           "note": "ADR-0027 board check; the classifier accuracy on the board is NOT measured (no labelled "
                   "vibration)"}
    (out_dir / "karar.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(v, indent=1))
    return 0 if v.get("pass") else 3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prerun")
    p.add_argument("--spi-hz", type=int, required=True, choices=SPI_GRID)
    p.add_argument("--drain", type=int, required=True, choices=DRAIN_GRID)
    p.add_argument("--seconds", type=float, default=40.0)
    p.add_argument("--device", default="/dev/spidev0.3")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_prerun)
    p = sub.add_parser("choose")
    p.add_argument("out_dir")
    p.set_defaults(func=cmd_choose)
    p = sub.add_parser("verdict")
    p.add_argument("out_dir")
    p.add_argument("--quick", action="store_true", help="rehearsal session (short durations): never passes")
    p.set_defaults(func=cmd_verdict)
    a = ap.parse_args(argv)
    return int(a.func(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
