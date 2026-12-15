"""Out-of-fold alarm-rule selection (pre-registered: docs/adr/0020-in-domain-statistical-rigour.md (c); SCI-04).

python -m training.alarm_oof --seeds 1                 # ADR-0020 -> benchmarks/dogrulama_2026-12-12/alarm_oof_secim.json
python -m training.alarm_oof --protocol adr0024        # ADR-0024: seeds 1-3, per seed + pooled, runtime parity
                                                       # -> benchmarks/dogrulama_2026-12-16/alarm_kanit_oof.json

Window probabilities come from the LOMO models (training.cv_lomo, last epoch) on flights that model never saw:
per fold the held-out healthy flight, the held-out motor's 5 % / 10 % flights and the ADR-0015 splices
healthy(k) -> M(k)_5 / M(k)_10. Rules: ADR-0016 consecutive grid, ADR-0017 voting grid (runtime EventStateMachine),
CUSUM and EWMA on z = logit(1 - P(normal)). Never runs on the test flights; the runtime default is not changed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.events import EventConfig, EventStateMachine, WindowResult, alarm_z  # noqa: E402
from training.rigour_common import (FOLDS, adr_commit, assert_no_test, fold_heldout,  # noqa: E402
                                    git_commit, lomo_run_dir, poisson_exact_ci, write_json)

FS, STRIDE, WIN = 375.0, 32, 128
MISS_AFTER_S, SKIP_START_S = 10.0, 2.0
MIN_FAULTY_FRACTION = 0.85
Z_CLIP = 6.0
CONSEC = [(e, x) for e in (2, 3, 4, 6, 8, 12) for x in (3, 6)]
VOTES = [(4, 6), (4, 8), (5, 8), (6, 8), (6, 10), (8, 12), (6, 12), (9, 12)]
CUSUM = [(k, h) for k in (0.0, 1.0, 2.0) for h in (2, 4, 8, 12, 16, 24)]
EWMA = [(lam, c) for lam in (0.05, 0.1, 0.2, 0.3, 0.5) for c in (-1.0, 0.0, 1.0, 2.0)]
FAMILY_ORDER = {"consecutive": 0, "vote": 1, "ewma": 2, "cusum": 3}
CLASSES = ["normal", "abnormal_vibration", "impact_or_shock"]


# --------------------------------------------------------------------------- streams


def stream_windows(t: np.ndarray, x: np.ndarray):
    starts = np.arange(0, len(x) - WIN + 1, STRIDE)
    return t[starts + WIN - 1], np.stack([x[s:s + WIN] for s in starts]).astype(np.float32)


def build_streams(cfg, seeds) -> Dict:
    from training.cv_lomo import load_model, predict_proba
    from training.event_eval import splice
    from training.validate_monitor import flight_stream

    raw = Path(cfg["raw_dir"]).expanduser()
    out = {}
    for fold in FOLDS:
        held = fold_heldout(fold)
        assert_no_test(held)
        fl = {f: flight_stream(raw, f, cfg) for f in held}
        h, f5, f10 = held
        specs = {"healthy": (h, *fl[h], None), f"faulty:{f5}": (f5, *fl[f5], None),
                 f"faulty:{f10}": (f10, *fl[f10], None)}
        for f in (f5, f10):
            t, x, ts = splice(*fl[h], *fl[f])
            specs[f"splice:{h}->{f}"] = (f"{h}->{f}", t, x, ts)
        for seed in seeds:
            model, ck = load_model(lomo_run_dir(fold, seed) / "last.pt")
            for key, (name, t, x, ts) in specs.items():
                tw, xw = stream_windows(t, x)
                p = predict_proba(model, ck, xw)
                out[(fold, seed, key)] = {"name": name, "t": tw, "p": p, "t0": float(t[0]), "t_end": float(t[-1]),
                                          "splice_s": ts}
        print(f"fold {fold}: streams ready", flush=True)
    return out


# --------------------------------------------------------------------------- rules -> ANOMALY flags


def flags_fsm(p: np.ndarray, t: np.ndarray, ec: EventConfig) -> np.ndarray:
    """ANOMALY flags of the runtime EventStateMachine (any alarm_mode) on a probability stream."""
    sm = EventStateMachine(cfg=ec)
    pred = p.argmax(1)
    out = np.zeros(len(p), bool)
    for i in range(len(p)):
        sm.update(WindowResult(float(t[i]), "oof", CLASSES[pred[i]], float(p[i].max()),
                               {c: float(v) for c, v in zip(CLASSES, p[i])}, True, [], 0.0, "torch-cpu", "lomo"))
        out[i] = sm.state.value == "ANOMALY"
    return out


def zscore(p: np.ndarray) -> np.ndarray:
    """z = logit(1 - P(normal)) clipped; element-wise the runtime's tiny_aero.events.alarm_z (one definition)."""
    return np.array([alarm_z(v) for v in np.asarray(p, dtype=np.float64)[:, 0]], dtype=np.float64)


def flags_cusum(z: np.ndarray, kappa: float, h: float) -> np.ndarray:
    s, active, out = 0.0, False, np.zeros(len(z), bool)
    for i, zi in enumerate(z):
        s = min(2 * h, max(0.0, s + zi - kappa))
        if not active and s >= h:
            active = True
        elif active and s <= 0.0:
            active = False
        out[i] = active
    return out


def flags_ewma(z: np.ndarray, lam: float, c: float) -> np.ndarray:
    e, active, out = float(z[0]), False, np.zeros(len(z), bool)
    for i, zi in enumerate(z):
        e = lam * zi + (1 - lam) * e if i else e
        if not active and e >= c:
            active = True
        elif active and e < c - 2.0:
            active = False
        out[i] = active
    return out


def rule_flags(rule, p, t):
    fam, a, b = rule
    if fam == "consecutive":
        return flags_fsm(p, t, EventConfig(enter_count=a, exit_count=b, latency_budget_ms=1e9))
    if fam == "vote":
        return flags_fsm(p, t, EventConfig(enter_count=6, exit_count=3, vote_k=a, vote_window=b, latency_budget_ms=1e9))
    z = zscore(p)
    return flags_cusum(z, a, b) if fam == "cusum" else flags_ewma(z, a, b)


# --------------------------------------------------------------------------- ADR-0015 measures on flags


def episodes(flags: np.ndarray) -> int:
    return int(np.sum(flags[1:] & ~flags[:-1]) + (1 if len(flags) and flags[0] else 0))


def evaluate(rule, streams: Dict, seeds) -> Dict:
    """ADR-0015 measures. An onset where the alarm is already active on the last pre-onset window counts as detected
    with 0 s delay (ADR-0015 definition, kept for the pre-registered selection). Such onsets are also counted
    separately (``onset_already_active``) and ``onset_detected_new_alarm`` excludes them: those are onsets where a
    new alarm started after the onset, within 10 s; ``onset_delay_median_new_alarm_s`` is the median delay over those
    (reporting only, added after review; the pre-registered selection is unchanged)."""
    hours, fa, fracs, delays, missed, n_on, pre_active, new_delays = 0.0, 0, [], [], 0, 0, 0, []
    for (fold, seed, key), s in streams.items():
        if seed not in seeds:
            continue
        fl = rule_flags(rule, s["p"], s["t"])
        if key == "healthy":
            hours += (s["t_end"] - s["t0"]) / 3600.0
            fa += episodes(fl)
        elif key.startswith("faulty:"):
            sel = (s["t"] - s["t0"]) >= SKIP_START_S
            fracs.append(float(fl[sel].mean()))
        else:
            n_on += 1
            ts = s["splice_s"]
            pre = s["t"] < ts
            if pre.any() and fl[pre][-1]:
                delays.append(0.0)
                pre_active += 1
                continue
            ent = np.where(fl & ~np.concatenate([[False], fl[:-1]]) & (s["t"] >= ts))[0]
            d = float(s["t"][ent[0]] - ts) if len(ent) else None
            if d is None or d > MISS_AFTER_S:
                missed += 1
            else:
                delays.append(d)
                new_delays.append(d)
    return {"healthy_minutes": round(hours * 60, 2), "false_alarms": fa,
            "false_alarms_per_hour": round(fa / hours, 1) if hours else None,
            "faulty_anomaly_fraction_mean": round(float(np.mean(fracs)), 4),
            "faulty_anomaly_fraction_min": round(float(np.min(fracs)), 4),
            "onset_detected": n_on - missed, "onset_total": n_on,
            "onset_already_active": pre_active, "onset_detected_new_alarm": n_on - missed - pre_active,
            "onset_delay_median_s": round(float(np.median(delays)), 3) if delays else None,
            "onset_delay_max_s": round(float(np.max(delays)), 3) if delays else None,
            "onset_delay_median_new_alarm_s": round(float(np.median(new_delays)), 3) if new_delays else None}


def all_rules() -> List:
    return ([("consecutive", e, x) for e, x in CONSEC] + [("vote", k, n) for k, n in VOTES]
            + [("ewma", lam, c) for lam, c in EWMA] + [("cusum", k, h) for k, h in CUSUM])


def runtime_cfg(rule) -> EventConfig:
    """EventConfig of the runtime for an ADR-0020 grid rule (ADR-0024 md. 1)."""
    fam, a, b = rule
    if fam == "consecutive":
        return EventConfig(enter_count=a, exit_count=b, latency_budget_ms=1e9)
    if fam == "vote":
        return EventConfig(enter_count=6, exit_count=3, vote_k=a, vote_window=b, latency_budget_ms=1e9)
    if fam == "ewma":
        return EventConfig(alarm_mode="ewma", ewma_lambda=a, ewma_c=b, latency_budget_ms=1e9)
    return EventConfig(alarm_mode="cusum", cusum_k=a, cusum_h=b, latency_budget_ms=1e9)


def feasible(r: Dict, budget: int) -> bool:
    return (r["false_alarms"] <= budget and r["onset_detected"] == r["onset_total"]
            and r["faulty_anomaly_fraction_mean"] >= MIN_FAULTY_FRACTION)


def select(rows: List[Dict]):
    """ADR-0020 (c) objective, unchanged in ADR-0024 md. 3."""
    feas = [r for r in rows if r["feasible"]]
    return min(feas, key=lambda r: (r["onset_delay_median_s"], r["onset_delay_max_s"], FAMILY_ORDER[r["family"]],
                                    rows.index(r))) if feas else None


def pareto(rows: List[Dict]) -> List[Dict]:
    pts = [r for r in rows if r["onset_delay_median_s"] is not None]
    return [r for r in pts if not any(o["false_alarms"] <= r["false_alarms"] and o["onset_delay_median_s"]
                                      <= r["onset_delay_median_s"] and (o["false_alarms"], o["onset_delay_median_s"])
                                      != (r["false_alarms"], r["onset_delay_median_s"]) for o in pts)]


def matched(rows: List[Dict], family: str) -> Dict:
    """ADR-0024 md. 3: most onsets, then fewest false alarms, then smallest median delay, then grid order."""
    fam = [r for r in rows if r["family"] == family]
    inf = float("inf")
    return min(fam, key=lambda r: (-r["onset_detected"], r["false_alarms"],
                                   inf if r["onset_delay_median_s"] is None else r["onset_delay_median_s"],
                                   rows.index(r)))


def with_ci(m: Dict) -> Dict:
    lo, hi = poisson_exact_ci(m["false_alarms"])
    h = m["healthy_minutes"] / 60.0
    return {**m, "false_alarms_count_ci95": [round(lo, 2), round(hi, 2)],
            "false_alarms_per_hour_ci95": [round(lo / h, 1), round(hi / h, 1)] if h else None,
            "onset_detection_rate": round(m["onset_detected"] / m["onset_total"], 4) if m["onset_total"] else None}


def parity_check(streams: Dict, rules: List) -> Dict:
    """Runtime EventStateMachine (alarm_mode ewma/cusum) vs flags_ewma/flags_cusum on every OOF stream."""
    n_streams, n_windows, mism = 0, 0, []
    for rule in rules:
        if rule[0] not in ("ewma", "cusum"):
            continue
        ec = runtime_cfg(rule)
        for key, s in streams.items():
            ref = rule_flags(rule, s["p"], s["t"])
            rt = flags_fsm(s["p"], s["t"], ec)
            n_streams += 1
            n_windows += len(ref)
            d = int(np.sum(ref != rt))
            if d:
                mism.append({"rule": list(rule), "stream": f"{key[0]}:s{key[1]}:{key[2]}", "windows_differ": d})
    return {"rules_checked": sum(1 for r in rules if r[0] in ("ewma", "cusum")), "stream_runs": n_streams,
            "windows_compared": n_windows, "mismatched_stream_runs": len(mism), "mismatches": mism[:20],
            "identical": not mism}


def main_adr0024(a) -> int:
    import torch

    torch.set_num_threads(a.threads)
    t0 = time.time()
    seeds = [1, 2, 3]
    out_dir = ROOT / "benchmarks" / "dogrulama_2026-12-16"
    adr = "docs/adr/0024-evidence-accumulating-alarm.md"
    cfg = json.loads((ROOT / "training/configs/dataset_375hz.json").read_text())
    streams = build_streams(cfg, seeds)
    rules = all_rules()
    rows = []
    for r in rules:
        pooled = with_ci(evaluate(r, streams, seeds))
        per_seed = {str(sd): with_ci(evaluate(r, streams, [sd])) for sd in seeds}
        spread = {k: [min(per_seed[str(sd)][k] for sd in seeds if per_seed[str(sd)][k] is not None),
                      max(per_seed[str(sd)][k] for sd in seeds if per_seed[str(sd)][k] is not None)]
                  if any(per_seed[str(sd)][k] is not None for sd in seeds) else None
                  for k in ("false_alarms", "onset_detected", "onset_already_active", "onset_detected_new_alarm",
                            "onset_delay_median_s", "onset_delay_median_new_alarm_s", "faulty_anomaly_fraction_mean")}
        rows.append({"family": r[0], "p1": r[1], "p2": r[2], **pooled, "per_seed": per_seed, "seed_spread_min_max": spread})
    minutes = rows[0]["healthy_minutes"]
    budget = int(np.floor(minutes / 10.0))
    for r in rows:
        r["feasible"] = feasible(r, budget)
        print(f"{r['family']:11s} {r['p1']:>5} {r['p2']:>5}: FA {r['false_alarms']:3d} "
              f"(seeds {[r['per_seed'][str(sd)]['false_alarms'] for sd in seeds]}) frac "
              f"{r['faulty_anomaly_fraction_mean']:.3f} onset {r['onset_detected']}/{r['onset_total']} "
              f"med {r['onset_delay_median_s']} max {r['onset_delay_max_s']} {'OK' if r['feasible'] else '--'}")
    chosen = select(rows)
    rule_passed = chosen is not None and not (chosen["family"] == "consecutive" and chosen["p1"] == 6
                                              and chosen["p2"] == 3)
    match = {f: matched(rows, f) for f in ("consecutive", "vote", "ewma", "cusum")}
    optin = {}
    for f in ("ewma", "cusum"):
        src = chosen if (chosen is not None and chosen["family"] == f) else match[f]
        optin[f] = {"p1": src["p1"], "p2": src["p2"],
                    "source": "selected (md. 4)" if src is chosen else "matched comparison (md. 3)"}
    # seed-1 reproduction of the committed ADR-0020 file
    committed = json.loads((ROOT / "benchmarks/dogrulama_2026-12-12/alarm_oof_secim.json").read_text())["grid"]
    keys = ("healthy_minutes", "false_alarms", "faulty_anomaly_fraction_mean", "faulty_anomaly_fraction_min",
            "onset_detected", "onset_total", "onset_delay_median_s", "onset_delay_max_s")
    diffs = []
    for r, c in zip(rows, committed):
        assert (r["family"], r["p1"], r["p2"]) == (c["family"], c["p1"], c["p2"])
        s1 = r["per_seed"]["1"]
        bad = {k: [c[k], s1[k]] for k in keys if c[k] != s1[k]}
        if bad:
            diffs.append({"rule": [r["family"], r["p1"], r["p2"]], "committed_vs_now": bad})
    parity = parity_check(streams, rules)
    cur = next(r for r in rows if r["family"] == "consecutive" and r["p1"] == 6 and r["p2"] == 3)
    res = {"protocol": adr, "adr_preregistration_commit": adr_commit(adr), "git_commit": git_commit(),
           "seeds": seeds, "test_flights_used": False,
           "probabilities": "LOMO last-epoch models (training.cv_lomo), held-out flights only; seed 1 lomo_runs/, "
                            "seeds 2-3 lomo_runs_adr0022/ (rigour_common.lomo_run_dir)",
           "simplification": "per-window decision = argmax; no UNKNOWN threshold, no idle gate (as ADR-0020)",
           "z_definition": "tiny_aero.events.alarm_z: logit(1 - P(normal)), P clipped [1e-9, 1-1e-9], z clipped [-6, 6]",
           "streams": sorted({f"{k[0]}:{k[2]}" for k in streams}),
           "stream_note": "the same flights are reused by the three seeds' models: pooled minutes are not independent",
           "onset_note": ("onset_detected follows ADR-0015: an onset where the alarm is already active on the last "
                          "pre-onset window (a false alarm in the healthy part of the splice, not counted as a false "
                          "alarm) counts as detected with 0 s delay. onset_already_active counts those; "
                          "onset_detected_new_alarm = onsets where a new alarm started within 10 s after the onset; "
                          "onset_delay_median_new_alarm_s = median delay over those onsets only (no 0 s entries). "
                          "Reporting only; the pre-registered selection uses onset_detected."),
           "budget": {"healthy_minutes_pooled": minutes, "allowed_false_alarms": budget, "rule": "<= 1 per 10 min"},
           "grid": rows, "chosen": chosen, "rule_passed": rule_passed,
           "decision": ("rule passed: run the one-shot event-level test (ADR-0024 md. 4)" if rule_passed else
                        "rule not passed: default unchanged, test NOT run (ADR-0024 md. 4)"),
           "runtime_default_changed": False,
           "matched_comparison": match, "optin_parameters": optin,
           "pareto_fa_vs_median_delay": pareto(rows),
           "current_default_6_3": cur,
           "seed1_reproduces_adr0020": {"identical": not diffs, "differences": diffs,
                                        "source": "benchmarks/dogrulama_2026-12-12/alarm_oof_secim.json"},
           "runtime_parity": parity,
           "seconds": round(time.time() - t0, 1)}
    print("chosen:", chosen and {k: chosen[k] for k in ("family", "p1", "p2")}, "rule_passed:", rule_passed)
    print("seed-1 reproduction identical:", not diffs, "parity identical:", parity["identical"])
    print("wrote", write_json("alarm_kanit_oof.json", res, out_dir=out_dir))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=("adr0020", "adr0024"), default="adr0020")
    ap.add_argument("--seeds", type=lambda s: [int(v) for v in s.split(",")], default=[1, 2, 3])
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    if a.protocol == "adr0024":
        return main_adr0024(a)
    import torch

    torch.set_num_threads(a.threads)
    t0 = time.time()
    cfg = json.loads((ROOT / "training/configs/dataset_375hz.json").read_text())
    streams = build_streams(cfg, a.seeds)
    rules: List = all_rules()
    rows = []
    for r in rules:
        m = evaluate(r, streams, a.seeds)
        rows.append({"family": r[0], "p1": r[1], "p2": r[2], **m})
    minutes = rows[0]["healthy_minutes"]
    budget = int(np.floor(minutes / 10.0))
    for r in rows:
        r["feasible"] = (r["false_alarms"] <= budget and r["onset_detected"] == r["onset_total"]
                         and r["faulty_anomaly_fraction_mean"] >= MIN_FAULTY_FRACTION)
        print(f"{r['family']:11s} {r['p1']:>5} {r['p2']:>5}: FA {r['false_alarms']:3d} frac "
              f"{r['faulty_anomaly_fraction_mean']:.3f} onset {r['onset_detected']}/{r['onset_total']} "
              f"med {r['onset_delay_median_s']} max {r['onset_delay_max_s']} {'OK' if r['feasible'] else '--'}")
    feas = [r for r in rows if r["feasible"]]
    chosen = min(feas, key=lambda r: (r["onset_delay_median_s"], r["onset_delay_max_s"], FAMILY_ORDER[r["family"]],
                                      rows.index(r))) if feas else None
    # Pareto front (FA vs median delay) for the no-feasible case and for context
    pts = [r for r in rows if r["onset_delay_median_s"] is not None]
    pareto = [r for r in pts if not any(o["false_alarms"] <= r["false_alarms"] and o["onset_delay_median_s"]
                                        <= r["onset_delay_median_s"] and (o["false_alarms"], o["onset_delay_median_s"])
                                        != (r["false_alarms"], r["onset_delay_median_s"]) for o in pts)]
    cur = next(r for r in rows if r["family"] == "consecutive" and r["p1"] == 6 and r["p2"] == 3)
    lo, hi = poisson_exact_ci(cur["false_alarms"])
    sel_path = ROOT / "benchmarks/dogrulama_2026-12-09/alarm_kaliciligi_secim.json"
    g16 = next(r for r in json.loads(sel_path.read_text())["grid"] if r["enter_count"] == 6 and r["exit_count"] == 3)
    insample = {k: g16[k] for k in ("false_alarms", "onset_delay_median_s", "onset_delay_max_s",
                                    "faulty_anomaly_fraction_mean")}
    insample["source"] = str(sel_path.relative_to(ROOT))
    res = {"protocol": "docs/adr/0020-in-domain-statistical-rigour.md (c)", "git_commit": git_commit(),
           "seeds": a.seeds, "test_flights_used": False, "runtime_default_changed": False,
           "probabilities": "LOMO last-epoch models (training.cv_lomo), held-out flights only",
           "simplification": "per-window decision = argmax; no UNKNOWN threshold, no idle gate",
           "streams": sorted({f"{k[0]}:{k[2]}" for k in streams}),
           "budget": {"healthy_minutes": minutes, "allowed_false_alarms": budget, "rule": "<= 1 per 10 min"},
           "grid": rows, "chosen": chosen, "pareto_fa_vs_median_delay": pareto,
           "current_default_6_3": {**cur, "false_alarms_count_ci95": [round(lo, 2), round(hi, 2)],
                                   "in_sample_adr16_train_val": insample},
           "seconds": round(time.time() - t0, 1)}
    print("chosen:", chosen)
    print("wrote", write_json("alarm_oof_secim.json", res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
