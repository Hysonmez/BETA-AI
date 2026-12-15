"""ADR-0030 evaluation: rest-state cross-sensor consistency monitor (off-board; never the test split).

Pre-registered in docs/adr/0030-rest-cross-sensor-consistency.md. Data sets:

* B1  board raw rest recording   benchmarks/o1_2026-12-11/kayit/dinlenme_01.csv (60 s, 375 Hz, no temperature)
* B2  board rest JSONL logs      gyro-bias proxy only (the logs hold 1 Hz health snapshots, no raw samples)
* V1  validation NO_FAULT4       full recording (ground + air), IMU 0/1/2, with the IMU temperature "T"
* V2  validation FAULT_M3_5/_10  same, secondary (propeller faults; at rest they are healthy sensors)
* INJ injections on V1 only      accel scale +5 %, gyro step +1 deg/s (x, y, z), stuck channel (6 channels)

The idle gate and the validator are the deployed ones (model/manifest.json idle_gate, preprocessing.validate_window);
windows are cut like the runtime (128 samples, stride 32). The classifier is not needed and not run.

python -m training.consistency_eval --out benchmarks/dogrulama_2026-12-16/tutarlilik
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.health import CONSISTENCY_FLAGS, CHANNEL_NAMES, ConsistencyMonitor  # noqa: E402
from tiny_aero.preprocessing import ValidatorConfig, is_idle, resample_uniform, validate_window  # noqa: E402

FS, W, STRIDE = 375.0, 128, 32
D2R = math.pi / 180.0
RAW = Path.home() / "code" / "tiny-aero-data" / "raw" / "uavfd"
BOARD_CSV = ROOT / "benchmarks" / "o1_2026-12-11" / "kayit" / "dinlenme_01.csv"
BOARD_JSONL = [
    "benchmarks/o1_2026-12-15/sensor_chain/rest_dlpf.jsonl.gz",
    "benchmarks/o1_2026-12-15/sensor_chain/rest_ardupilot-1125.jsonl.gz",
    "benchmarks/o1_2026-12-15/sensor_chain/rest_ardupilot-375.jsonl.gz",
    "benchmarks/o1_2026-12-14/dayaniklilik_fifo/live_fifo.jsonl.gz",
    "benchmarks/o1_2026-12-11/dayaniklilik_15dk/live_tidl_15dk.jsonl.gz",
]
VAL_PRIMARY = ["NO_FAULT4"]
VAL_SECONDARY = ["FAULT_M3_5", "FAULT_M3_10"]
EXPECT = {"scale": "yercekimi_normu", "gyro": "jiroskop_tutarsiz", "stuck": "eksen_takili"}
INJ_OFFSET_S = 0.5   # injection point: 0.5 s after the later of (span start, baseline ready)
DETECT_WINDOWS = 3   # expected flag on by the 3rd idle window that is fully after the injection


def idle_gate() -> Dict[str, float]:
    return json.loads((ROOT / "model" / "manifest.json").read_text(encoding="utf-8"))["idle_gate"]


# ---------------------------------------------------------------------------------------------- streaming
def stream_segments(segments, gate, timing: Optional[List[float]] = None) -> Dict[str, Any]:
    """segments: list of (t[n], x[n,6], temp[n] or None), uniform 375 Hz each. One ConsistencyMonitor for all.
    Returns per-window info (segment, start sample, t, idle, records, last values) and the monitor."""
    cm = ConsistencyMonitor()
    vcfg = ValidatorConfig(sample_rate_hz=FS)
    wins: List[Dict[str, Any]] = []
    for si, (t, x, temp) in enumerate(segments):
        for s in range(0, len(x) - W + 1, STRIDE):
            tw, xw = t[s:s + W], x[s:s + W]
            rep = validate_window(tw, xw, vcfg)
            idle = bool(rep.ok and is_idle(xw, gate))
            tc = None if temp is None else float(temp[s + W - 1])
            t0 = time.perf_counter_ns()
            recs = cm.update(float(tw[-1]), xw, valid=rep.ok, idle=idle, temp_c=tc)
            if timing is not None and rep.ok and idle:
                timing.append((time.perf_counter_ns() - t0) / 1e3)
            wins.append({"seg": si, "s": s, "t": float(tw[-1]), "idle": idle, "valid": rep.ok, "recs": recs,
                         "active": [k for k in CONSISTENCY_FLAGS if cm.active[k]],
                         "last": dict(cm.last) if idle else None, "ready": cm.n0 is not None})
    return {"cm": cm, "wins": wins}


def summarize(res: Dict[str, Any]) -> Dict[str, Any]:
    cm, wins = res["cm"], res["wins"]
    idle = [w for w in wins if w["idle"]]
    ev = [r for w in wins for r in w["recs"]]
    lasts = [w["last"] for w in idle if w["last"]]
    ready_t = next((w["t"] for w in wins if w["ready"]), None)
    out = {
        "windows": len(wins), "valid_windows": sum(w["valid"] for w in wins), "idle_windows": len(idle),
        "idle_s_approx": round(len(idle) * STRIDE / FS, 1), "baseline_ready_t_s": ready_t,
        "flag_onsets": {k: sum(1 for r in ev if r["flag"] == k and r["active"]) for k in CONSISTENCY_FLAGS},
        "flag_idle_windows": {k: sum(1 for w in idle if k in w["active"]) for k in CONSISTENCY_FLAGS},
        "first_onsets": [{"t": round(r["t_mono"], 3), "flag": r["flag"], "reason": r["reason"]}
                         for r in ev if r["active"]][:10],
    }
    if lasts:
        ng = np.array([v["gravity_norm_g"] for v in lasts])
        out["gravity_norm_g"] = {"min": float(ng.min()), "median": float(np.median(ng)), "max": float(ng.max())}
        out["max_abs_norm_rel_baseline"] = float(max(abs(v["norm_rel_baseline"]) for v in lasts))
        out["max_tilt_deg"] = float(max(v["tilt_deg"] for v in lasts))
        out["max_rot_perp_deg"] = float(max(v["rot_perp_deg"] for v in lasts))
        out["max_gyro_residual_dps"] = float(max(v["gyro_residual_dps"] for v in lasts))
        out["windows_with_stuck_channel"] = sum(1 for v in lasts if v["stuck_channels"])
    out["bias_temp_end"] = cm.bias_temperature()
    out["n_flag_onsets_total"] = sum(out["flag_onsets"].values())
    return out


# ---------------------------------------------------------------------------------------------- data
def board_csv() -> List:
    d = np.loadtxt(BOARD_CSV, delimiter=",", skiprows=1)
    t, x = d[:, 0], d[:, 1:7]
    tg, xg = resample_uniform(t, x, FS)  # the recording is already ~375 Hz; this only regularises the grid
    return [(tg, xg.astype(np.float64), None)]


def load_full_recording(flight: str, imu: int):
    """Whole recording (ground + air) of one IMU: t, [acc, gyr], temperature. Contiguous 375 Hz segments."""
    import scipy.io as sio

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sio.loadmat(RAW / f"{flight}.mat", squeeze_me=True, variable_names=["IMU_label", f"IMU_{imu}"])
    lab = list(m["IMU_label"])
    a = m.get(f"IMU_{imu}")
    if a is None or np.ndim(a) != 2:
        return []
    t = a[:, lab.index("TimeUS")] * 1e-6
    cols = [lab.index(c) for c in ("AccX", "AccY", "AccZ", "GyrX", "GyrY", "GyrZ", "T")]
    v = a[:, cols].astype(np.float64)
    segs = []
    breaks = np.where(np.diff(t) > 0.05)[0]
    for s, e in zip(np.concatenate([[0], breaks + 1]), np.concatenate([breaks + 1, [len(t)]])):
        if t[e - 1] - t[s] < W / FS:
            continue
        tg, vg = resample_uniform(t[s:e], v[s:e], FS)
        segs.append((tg, vg[:, :6].astype(np.float64), vg[:, 6].astype(np.float64)))
    return segs


def jsonl_gyro_proxy(path: Path, cfg_gyro_tol: float = 0.5, baseline_s: float = 3.0, enter: int = 2):
    """B2 proxy: health-snapshot gyro bias EWMA (tau 5 s, idle windows) vs its value once baseline_s of idle
    windows were seen. Counts onsets of |change| > gyro_tol held for ``enter`` consecutive snapshots."""
    recs = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("kind") == "health" and r.get("gyro_bias_dps") is not None:
                recs.append(r)
    ref = None
    run = onsets = 0
    on = False
    max_dev = 0.0
    n_eval = 0
    for r in recs:
        if ref is None:
            if r.get("n_idle", 0) * STRIDE / FS >= baseline_s:
                ref = np.asarray(r["gyro_bias_dps"], dtype=np.float64)
            continue
        dev = float(np.linalg.norm(np.asarray(r["gyro_bias_dps"]) - ref))
        n_eval += 1
        max_dev = max(max_dev, dev)
        if dev > cfg_gyro_tol:
            run += 1
            if not on and run >= enter:
                on, onsets = True, onsets + 1
        else:
            run = 0
            on = False
    idle_frac = (recs[-1]["n_idle"] / recs[-1]["n_windows"]) if recs and recs[-1].get("n_windows") else None
    return {"log": str(path.relative_to(ROOT)), "health_records": len(recs), "evaluated_records": n_eval,
            "idle_fraction_end": idle_frac, "max_bias_change_dps": max_dev, "proxy_onsets": onsets}


# ---------------------------------------------------------------------------------------------- injection
def idle_spans(wins) -> List[List[int]]:
    spans, cur = [], []
    for i, w in enumerate(wins):
        if w["idle"] and cur and wins[cur[-1]]["seg"] == w["seg"] and i == cur[-1] + 1:
            cur.append(i)
        elif w["idle"]:
            if cur:
                spans.append(cur)
            cur = [i]
        else:
            if cur:
                spans.append(cur)
            cur = []
    if cur:
        spans.append(cur)
    return spans


def inject(segments, seg_i: int, s_inj: int, kind: str, axis: int):
    out = []
    for i, (t, x, temp) in enumerate(segments):
        if i == seg_i:
            x = x.copy()
            if kind == "scale":
                x[s_inj:, :3] *= 1.05
            elif kind == "gyro":
                x[s_inj:, 3 + axis] += 1.0 * D2R
            elif kind == "stuck":
                x[s_inj:, axis] = x[s_inj, axis]
        out.append((t, x, temp))
    return out


def injection_trials(segments, clean, gate, label: str) -> List[Dict[str, Any]]:
    wins = clean["wins"]
    ready_t = next((w["t"] for w in wins if w["ready"]), None)
    trials = []
    if ready_t is None:
        return trials
    for span in idle_spans(wins):
        w0 = wins[span[0]]
        t_min = max(w0["t"], ready_t) + INJ_OFFSET_S
        # first window of the span that ends at/after t_min: inject at its first sample
        k_inj = next((k for k in span if wins[k]["t"] >= t_min), None)
        if k_inj is None:
            continue
        seg_i, s_inj = wins[k_inj]["seg"], wins[k_inj]["s"]
        span_end_t = wins[span[-1]]["t"]
        variants = [("scale", 0)] + [("gyro", a) for a in range(3)] + [("stuck", c) for c in range(6)]
        for kind, axis in variants:
            res = stream_segments(inject(segments, seg_i, s_inj, kind, axis), gate)
            fw = res["wins"]
            # idle windows fully after the injection, inside the clean span's time range
            post = [i for i, w in enumerate(fw) if w["seg"] == seg_i and w["s"] >= s_inj and w["idle"]
                    and w["t"] <= span_end_t]
            name = (kind if kind == "scale" else f"{kind}_{'xyz'[axis]}" if kind == "gyro"
                    else f"stuck_{CHANNEL_NAMES[axis]}")
            tr = {"data": label, "variant": name, "kind": kind, "t_inj": round(float(segments[seg_i][0][s_inj]), 3),
                  "span_idle_windows_after": len(post), "evaluable": len(post) >= DETECT_WINDOWS}
            exp = EXPECT[kind]
            if tr["evaluable"]:
                hit = next((j for j, i in enumerate(post) if exp in fw[i]["active"]), None)
                tr["detected"] = hit is not None and hit < DETECT_WINDOWS
                tr["detect_idle_window"] = None if hit is None else hit + 1
                # any other flag that came on in those windows (information)
                tr["other_flags"] = sorted({k for i in post[:DETECT_WINDOWS] for k in fw[i]["active"] if k != exp})
                last = [i for i in post if fw[i]["last"]]
                tr["bias_temp_end_of_span"] = None
                # (c) bias/temperature tag at the end of the injected span (information only)
                if kind == "gyro" and last:
                    cm2 = stream_until(inject(segments, seg_i, s_inj, kind, axis), gate, fw[last[-1]]["t"])
                    tr["bias_temp_end_of_span"] = cm2.bias_temperature()
            trials.append(tr)
    return trials


def stream_until(segments, gate, t_stop: float) -> ConsistencyMonitor:
    cm = ConsistencyMonitor()
    vcfg = ValidatorConfig(sample_rate_hz=FS)
    for t, x, temp in segments:
        for s in range(0, len(x) - W + 1, STRIDE):
            tw, xw = t[s:s + W], x[s:s + W]
            if tw[-1] > t_stop:
                return cm
            rep = validate_window(tw, xw, vcfg)
            cm.update(float(tw[-1]), xw, valid=rep.ok, idle=bool(rep.ok and is_idle(xw, gate)),
                      temp_c=None if temp is None else float(temp[s + W - 1]))
    return cm


# ---------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gate = idle_gate()

    # B1 board raw rest + CPU cost
    timing: List[float] = []
    b1 = summarize(stream_segments(board_csv(), gate, timing))
    b1["source"] = str(BOARD_CSV.relative_to(ROOT))
    tm = np.asarray(timing)
    cost = {"what": "ConsistencyMonitor.update per idle window (128x6), this machine, Python/numpy",
            "n": int(len(tm)), "mean_us": float(tm.mean()), "p50_us": float(np.median(tm)),
            "p95_us": float(np.percentile(tm, 95)), "p99_us": float(np.percentile(tm, 99))}
    # B2 board JSONL proxy
    b2 = [jsonl_gyro_proxy(ROOT / p) for p in BOARD_JSONL]

    # V1/V2 validation clean + INJ
    val: Dict[str, Any] = {}
    trials: List[Dict[str, Any]] = []
    for flight in VAL_PRIMARY + VAL_SECONDARY:
        for imu in (0, 1, 2):
            segs = load_full_recording(flight, imu)
            if not segs:
                continue
            key = f"{flight}/IMU{imu}"
            clean = stream_segments(segs, gate)
            s = summarize(clean)
            temps = np.concatenate([seg[2] for seg in segs])
            s["temp_range_c"] = [float(temps.min()), float(temps.max())]
            s["role"] = "birincil" if flight in VAL_PRIMARY else "ikincil"
            val[key] = s
            if flight in VAL_PRIMARY:
                trials += injection_trials(segs, clean, gate, key)

    def rate(kind):
        ev = [t for t in trials if t["kind"] == kind and t["evaluable"]]
        return {"evaluable": len(ev), "detected": sum(t["detected"] for t in ev),
                "not_evaluable": sum(1 for t in trials if t["kind"] == kind and not t["evaluable"])}

    k1_board = b1["n_flag_onsets_total"] == 0
    k1_val = all(v["n_flag_onsets_total"] == 0 for v in val.values() if v["role"] == "birincil")
    rates = {k: rate(k) for k in EXPECT}
    imus_with = {k: sorted({t["data"] for t in trials if t["kind"] == k and t["evaluable"]}) for k in EXPECT}
    k2 = all(r["evaluable"] > 0 and r["detected"] == r["evaluable"] for r in rates.values())
    k2_cov = all(len(imus_with[k]) == 3 for k in EXPECT)
    verdict = {
        "K1_board_raw_zero_flags": k1_board,
        "K1_val_no_fault_zero_flags": k1_val,
        "K2_injections_all_detected_within_3": k2,
        "K2_each_kind_on_all_3_imus": k2_cov,
        "K3_board_jsonl_proxy_zero_onsets_info": all(b["proxy_onsets"] == 0 for b in b2),
        "secondary_FAULT_M3_zero_flags_info": all(v["n_flag_onsets_total"] == 0 for v in val.values()
                                                   if v["role"] == "ikincil"),
        "result": "olumlu" if (k1_board and k1_val and k2 and k2_cov) else "olumsuz",
    }
    (out / "kart_dinlenme.json").write_text(json.dumps({"B1_raw": b1, "B2_jsonl_proxy": b2, "cpu_cost": cost},
                                                       indent=2, ensure_ascii=False) + "\n")
    (out / "dogrulama_temiz.json").write_text(json.dumps(val, indent=2, ensure_ascii=False) + "\n")
    (out / "enjeksiyon.json").write_text(json.dumps({"rates": rates, "imus_with_evaluable": imus_with,
                                                     "trials": trials}, indent=2, ensure_ascii=False) + "\n")
    (out / "karar.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"verdict": verdict, "rates": rates, "cost": cost}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
