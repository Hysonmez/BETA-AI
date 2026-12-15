"""Pre-registered gate for live sensor-fault injection (ADR-0029, docs/adr/0029-live-sensor-fault-injection.md).

    python3 scripts/sensor_fault_gate.py timeline                    # "<seconds> <command>" lines (board script)
    python3 scripts/sensor_fault_gate.py simulate --out sim.jsonl    # fast off-board run: simulated chip + real driver
    python3 scripts/sensor_fault_gate.py score <log.jsonl[.gz]> [--out karar.json]

The faults (freeze, dropout, saturate, gyro drift) are injected in SOFTWARE into the sensor stream
(``live --stimulus inject-*``, control commands ``on <fault>``): simulated data, labelled ``+inject`` / ``simule``.
``score`` applies rule K1-K4 of the ADR (thresholds derived from the code, fixed before the first evaluation) and
prints the verdict; exit code 0 = GEÇTİ, 1 = KALDI, 2 = log unreadable. Needs ``src`` on PYTHONPATH (tiny_aero).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parents[1]
if str(HERE / "src") not in sys.path:
    sys.path.insert(0, str(HERE / "src"))

from tiny_aero.stimulus import FAULTS, GYRO_DRIFT_DPS_PER_S  # noqa: E402

REST_S = 120.0  # K3: at-rest phase before the first fault and after the clearing time
PRE_S = 125.0  # timeline: rest from the first window to the first fault (>= REST_S + margin)
FAULT_ON_S = {"freeze": 3.0, "dropout": 3.0, "saturate": 3.0, "gyro-drift": 15.0}
GAP_S = 10.0  # off between two faults
POST_MARGIN_S = 5.0
STRIDE = 32  # live default (--stride)
RECOVER_WINDOWS = 3  # K2
SOFT = ("saturation", "excessive_jitter", "sensor_flag_partial")
NOTE = ("Enjekte arızalar gerçek IMU akışına yazılımda eklenmiş SİMÜLASYON VERİSİDİR (kaynak '+inject', günlükte "
        "'simule'); fiziksel sensör arızası değildir.")


# ------------------------------------------------------------------------------------------------- parameters
def params(model_dir: Optional[str] = None, stride: int = STRIDE) -> Dict[str, float]:
    """Every number the rule uses, derived from the deployed model's manifest and health config."""
    from tiny_aero.contracts import ModelManifest
    from tiny_aero.inference import default_model_dir
    from tiny_aero.monitor import load_health_config

    md = Path(model_dir) if model_dir else default_model_dir()
    m = ModelManifest.load(md / "manifest.json")
    hc = load_health_config(md)
    fs, win = float(m.sample_rate_hz), int(m.window)
    window_s, stride_s = win / fs, stride / fs
    return {
        "rate_hz": fs, "window": win, "stride": stride, "period_s": 1.0 / fs, "window_s": window_s,
        "stride_s": stride_s, "bias_limit_dps": hc.bias_limit_dps, "bias_tau_s": hc.bias_tau_s,
        "drift_horizon_s": hc.drift_horizon_s, "gyro_drift_dps_per_s": GYRO_DRIFT_DPS_PER_S,
        # K1 gyro: EWMA lag to a ramp (tau) + window-mean age (one window) + decision grid (one stride)
        "gyro_T_s": hc.bias_tau_s + window_s + stride_s,
        "gyro_cross_s": hc.bias_limit_dps / GYRO_DRIFT_DPS_PER_S,
        # K3: drift history forgets the ramp (horizon) + last ramp window + decimation/decision margin
        "clear_s": hc.drift_horizon_s + window_s + 2 * stride_s,
        "rest_s": REST_S,
    }


def timeline(p: Dict[str, float]) -> List[Tuple[float, str]]:
    """[(seconds, command)] from the first window on; the last phase covers clearing + rest after + margin."""
    out: List[Tuple[float, str]] = [(PRE_S, "off")]
    for i, f in enumerate(FAULTS):
        out.append((FAULT_ON_S[f], f"on {f}"))
        if i + 1 < len(FAULTS):
            out.append((GAP_S, "off"))
    out.append((float(math.ceil(p["clear_s"] + p["rest_s"] + POST_MARGIN_S)), "off"))
    return out


# ---------------------------------------------------------------------------------------------------- reading
def read_log(path: str) -> Tuple[List[dict], int]:
    opener = gzip.open if str(path).endswith(".gz") else open
    recs, bad = [], 0
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(r, dict):
                recs.append(r)
            else:
                bad += 1
    return recs, bad


def _gyro_transitions(recs: List[dict]) -> List[Tuple[float, bool]]:
    out = []
    for r in recs:
        if r.get("kind") != "health_event":
            continue
        for g in (r, r.get("gyro")):
            if isinstance(g, dict) and g.get("flag") == "gyro_bias_drift":
                out.append((float(g["t_mono"]), bool(g.get("active"))))
    return sorted(out)


def _gyro_state_at(trans: List[Tuple[float, bool]], t: float) -> bool:
    st = False
    for tt, a in trans:
        if tt > t:
            break
        st = a
    return st


def _gyro_active_in(trans, snaps, a: float, b: float) -> bool:
    if _gyro_state_at(trans, a):
        return True
    if any(a <= t <= b and act for t, act in trans):
        return True
    return any(a <= s["t_mono"] <= b and "gyro_bias_drift" in (s.get("sensor_flags") or []) for s in snaps)


# ---------------------------------------------------------------------------------------------------- scoring
def score(recs: List[dict], p: Dict[str, float]) -> Dict[str, object]:
    per, win_span = p["period_s"], (p["window"] - 1) * p["period_s"]
    wins = sorted((r for r in recs if r.get("kind") == "window"), key=lambda r: r["t_mono"])
    stim = [r for r in recs if r.get("kind") == "stimulus"]
    events = [r for r in recs if r.get("kind") == "event"]
    resets = [r for r in recs if r.get("kind") == "window_reset"]
    snaps = [r for r in recs if r.get("kind") == "health"]
    trans = _gyro_transitions(recs)
    src = next((w.get("source") for w in wins), None)

    faults = []  # (name, start, stop)
    t_on_real: Dict[str, float] = {}  # informational: logged activation instant (newer logs only)
    for i, r in enumerate(stim):
        mode = str(r.get("mode", ""))
        if r.get("active") and mode.startswith("on:"):
            if r.get("fault_t_on") is not None:
                t_on_real[mode[3:]] = float(r["fault_t_on"])
            stop = stim[i + 1]["t_mono"] if i + 1 < len(stim) else None
            faults.append((mode[3:], float(r["t_mono"]), None if stop is None else float(stop)))
    names = [f[0] for f in faults]
    plan_ok = sorted(names) == sorted(FAULTS) and all(f[2] is not None for f in faults) and bool(wins)
    res: Dict[str, object] = {"plan": {"gecti": plan_ok, "arizalar": names,
                                       "beklenen": list(FAULTS), "pencere": len(wins)}}
    if not plan_ok:
        res.update(karar="KALDI", neden="plan: dört arıza tam bir kez uygulanmamış ya da pencere yok")
        return res

    def after(t0, t_next=math.inf):
        return [w for w in wins if t0 <= w["t_mono"] < t_next]

    def post(stop, t_next=math.inf):
        return [w for w in wins if w["t_mono"] - win_span >= stop and w["t_mono"] < t_next]

    def inv_event_after(t0):
        return next((e for e in events if e.get("state") == "SENSOR_INVALID" and e["t_mono"] >= t0), None)

    k1, k2 = {}, {}
    starts = [f[1] for f in faults]
    for idx, (name, start, stop) in enumerate(faults):
        t_next = starts[idx + 1] if idx + 1 < len(faults) else math.inf
        aw = after(start, stop)
        d: Dict[str, object] = {"baslangic": start, "durus": stop, "sure_s": round(stop - start, 3)}
        if name == "freeze":
            hit = next((k + 1 for k, w in enumerate(aw[:2])
                        if {"frozen_accel", "frozen_gyro"} <= set(w.get("issues") or [])), None)
            ev = inv_event_after(start)
            ok_ev = len(aw) >= 3 and ev is not None and ev["t_mono"] <= aw[2]["t_mono"]
            d.update(frozen_pencere=hit, sensor_invalid_t=None if ev is None else ev["t_mono"],
                     gecti=hit is not None and ok_ev)
        elif name == "dropout":
            rs = next((r for r in resets if abs(r["t_mono"] - start) <= per + 1e-9), None)
            gap = bool(aw) and "timestamp_gap" in (aw[0].get("issues") or [])
            ev = inv_event_after(start)
            ok_ev = len(aw) >= 2 and ev is not None and ev["t_mono"] <= aw[1]["t_mono"]
            d.update(tampon_sifirlama_t=None if rs is None else rs["t_mono"], ilk_pencere_timestamp_gap=gap,
                     sensor_invalid_t=None if ev is None else ev["t_mono"], gecti=rs is not None and gap and ok_ev)
            if name in t_on_real:  # informational only, not part of the verdict: K1 is measured from 'start'
                d.update(gercek_baslangic_t=t_on_real[name], baslangic_kaymasi_s=round(start - t_on_real[name], 6))
        elif name == "saturate":
            sat = bool(aw) and "saturation" in (aw[0].get("issues") or [])
            d.update(ilk_pencere_saturation=sat, gecti=sat)
        elif name == "gyro-drift":
            t_c = start + p["gyro_cross_s"]
            limit = t_c + p["gyro_T_s"]
            pre_active = _gyro_state_at(trans, start)
            t_flag = next((t for t, a in trans if a and t >= start), None)
            enough = stop >= limit
            ok = (not pre_active) and t_flag is not None and t_flag <= limit
            d.update(esik_gecisi_t=t_c, sinir_t=limit, bayrak_t=t_flag,
                     bayrak_gecikme_esikten_s=None if t_flag is None else round(t_flag - t_c, 3),
                     baslangicta_etkin=pre_active, belirsiz=not enough, gecti=ok and enough)
        k1[name] = d
        pw = post(stop, t_next)[:RECOVER_WINDOWS]
        if name == "gyro-drift":
            rec = next((k + 1 for k, w in enumerate(pw) if w.get("valid")), None)
        else:
            rec = next((k + 1 for k, w in enumerate(pw) if w.get("valid") and not w.get("issues")), None)
        k2[name] = {"donus_penceresi": rec, "gecti": rec is not None}

    # K3: rest before / after
    def phase(a, b):
        ws = [w for w in wins if a <= w["t_mono"] <= b]
        al = {"gecersiz_pencere": sum(1 for w in ws if not w.get("valid")),
              "sensor_invalid_olayi": sum(1 for e in events if e.get("state") == "SENSOR_INVALID" and a <= e["t_mono"] <= b),
              "tampon_sifirlama": sum(1 for r in resets if a <= r["t_mono"] <= b),
              "gyro_bias_drift_etkin": _gyro_active_in(trans, snaps, a, b)}
        soft = {}
        for w in ws:
            for i in w.get("issues") or []:
                if i in SOFT:
                    soft[i] = soft.get(i, 0) + 1
        covered = bool(wins) and wins[0]["t_mono"] <= a and wins[-1]["t_mono"] >= b
        n_al = al["gecersiz_pencere"] + al["sensor_invalid_olayi"] + al["tampon_sifirlama"] + int(al["gyro_bias_drift_etkin"])
        return {"aralik": [a, b], "pencere": len(ws), "kaplandi": covered, "alarmlar": al,
                "yumusak_nedenler_bilgi": soft, "gecti": covered and n_al == 0}

    t1 = min(starts)
    t_last = max(f[2] for f in faults)
    a_after = t_last + p["clear_s"]
    k3 = {"once": phase(t1 - p["rest_s"], t1), "sonra": phase(a_after, a_after + p["rest_s"])}

    # K4: labels
    no_tag = sum(1 for w in wins if "+inject" not in str(w.get("source", "")))
    miss = []
    for name, start, stop in faults:
        for w in wins:
            if w["t_mono"] >= start + per and w["t_mono"] - win_span < stop - per and w.get("simule") is not True:
                miss.append((name, w["t_mono"]))
    pre_sim = sum(1 for w in wins if w["t_mono"] < t1 and w.get("simule") is not False)
    post_sim = sum(1 for w in wins if a_after <= w["t_mono"] <= a_after + p["rest_s"] and w.get("simule") is not False)
    stim_lab = all(r.get("simule") is True for r in stim)
    k4 = {"inject_etiketsiz_pencere": no_tag, "simule_olmayan_ariza_penceresi": len(miss),
          "dinlenmede_simule_ya_da_etiketsiz": pre_sim + post_sim, "stimulus_kayitlari_simule": stim_lab,
          "gecti": no_tag == 0 and not miss and pre_sim + post_sim == 0 and stim_lab}

    ok = (all(d["gecti"] for d in k1.values()) and all(d["gecti"] for d in k2.values())
          and k3["once"]["gecti"] and k3["sonra"]["gecti"] and k4["gecti"])
    res.update(K1=k1, K2=k2, K3=k3, K4=k4, karar="GEÇTİ" if ok else "KALDI")
    res["kaynak"] = src
    res["kart_olcumu"] = bool(src) and not str(src).startswith(("dryrun-sim:", "synthetic"))
    return res


# ------------------------------------------------------------------------------------------------- simulation
class _Until:
    def __init__(self, clock, t_end):
        self.clock, self.t_end = clock, t_end

    def __bool__(self):
        return self.clock() >= self.t_end


def _git_sha() -> str:
    """Commit of the code that ran: $TINY_AERO_GIT_SHA (e.g. passed into a container without .git), else git."""
    sha = os.environ.get("TINY_AERO_GIT_SHA", "").strip()
    if sha:
        return sha
    try:
        r = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True,
                           text=True, timeout=10)
        return r.stdout.strip() or "bilinmiyor"
    except (OSError, subprocess.SubprocessError):
        return "bilinmiyor"


def simulate(out: str, model_dir: Optional[str] = None, seed: int = 0, plan=None,
             health_cfg=None) -> Dict[str, object]:
    """Fast off-board run of the timeline: SimClock + simulated ICM-20948 + the real driver + InjectingProvider +
    run_stream with the deployed model on CPU. Source id 'dryrun-sim:...' (never a board measurement)."""
    from tiny_aero.events import JsonlLogger
    from tiny_aero.inference import OnnxModel, default_model_dir
    from tiny_aero.monitor import Monitor
    from tiny_aero.runtime import run_stream
    from tiny_aero.sensors.icm20948_spi import Icm20948Config, Icm20948Provider, divider_for_rate
    from tiny_aero.sensors.sim_icm20948 import SimClock, SimIcm20948
    from tiny_aero.stimulus import InjectingProvider, StimulusControl

    model = OnnxModel(Path(model_dir) if model_dir else default_model_dir(), backend="cpu")
    m = model.manifest
    p = params(model_dir)
    plan = plan or timeline(p)
    clock = SimClock()
    sim = SimIcm20948(clock, seed=seed)
    prov = Icm20948Provider(Icm20948Config(sample_rate_div=divider_for_rate(m.sample_rate_hz)), transport=sim,
                            clock=clock, sleep=clock.sleep, settle_sleep=clock.sleep)
    prov.source_id = "dryrun-sim:" + prov.source_id
    t0 = clock() + m.window / m.sample_rate_hz  # timeline starts at the first window, as in the board script
    edges, acc = [], 0.0
    for k, (dur, cmd) in enumerate(plan):
        edges.append((acc, f"{cmd} # {k}"))
        acc += dur

    def reader(_path):
        t = clock() - t0
        cur = "off"
        for a, c in edges:
            if t >= a:
                cur = c
        return cur

    ctl = StimulusControl("/nonexistent", reader=reader, allow_faults=True)
    inj = InjectingProvider(prov, ctl, kind="inject-freeze")
    mon = Monitor(model, stride=STRIDE, health_cfg=health_cfg) if health_cfg is not None else None
    with open(out, "w", encoding="utf-8") as fh, inj:
        lg = JsonlLogger(fh)
        lg.write("simulation", {"adr": "ADR-0029", "simule": True, "not": NOTE, "seed": seed, "git": _git_sha(),
                                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "plan": [[d, c] for d, c in plan]})
        stats = run_stream(inj, model, lg, stride=STRIDE, stop=_Until(clock, t0 + acc), measure_e2e=False,
                           spectrum_every_s=0, monitor=mon)
    return {"windows": stats.windows, "samples": stats.samples, "injected_drops": inj.injected_drops}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("timeline")
    t.add_argument("--model-dir", default=None)
    s = sub.add_parser("simulate")
    s.add_argument("--out", required=True)
    s.add_argument("--model-dir", default=None)
    s.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("score")
    c.add_argument("log")
    c.add_argument("--out", default=None)
    c.add_argument("--model-dir", default=None)
    c.add_argument("--stride", type=int, default=STRIDE)
    a = ap.parse_args(argv)
    if a.cmd == "timeline":
        for dur, cmd in timeline(params(a.model_dir)):
            print(f"{dur:g} {cmd}")
        return 0
    if a.cmd == "simulate":
        info = simulate(a.out, a.model_dir, a.seed)
        print(json.dumps(info), file=sys.stderr)
        return 0
    p = params(a.model_dir, a.stride)
    try:
        recs, bad = read_log(a.log)
    except (OSError, ValueError, EOFError) as exc:
        print(f"günlük okunamadı: {exc}", file=sys.stderr)
        return 2
    res = {"adr": "ADR-0029", "not": NOTE, "gunluk": Path(a.log).name, "bozuk_satir": bad,
           "parametreler": p, **score(recs, p)}
    text = json.dumps(res, ensure_ascii=False, indent=2)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"ADR-0029 sensör arızası kapısı: {res['karar']}", file=sys.stderr)
    return 0 if res["karar"] == "GEÇTİ" else 1


if __name__ == "__main__":
    sys.exit(main())
