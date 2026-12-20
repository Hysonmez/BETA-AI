"""Paket seviyesinde sanal RF kanalı.

Her koşu için iki kayıt üretir:
  reference_log : tüm paketler (kaybolanlar dahil) + gerçek gecikme + kesinti bayrağı
  receiver_log  : yalnızca alıcının gördüğü paketler (seq, tx_ts, rx_time)
"""
import json
import numpy as np
import pandas as pd

from .config import SIM, SCENARIOS


def sample_params(scenario, rng, duration):
    p = dict(
        base_latency_s=float(rng.uniform(0.02, 0.08)),
        jitter_s=float(rng.uniform(0.003, 0.015)),      # üstel jitter ortalaması
        loss_p=float(rng.uniform(0.0, 0.01)),
        ramp_start_s=None, ramp_duration_s=None, ramp_extra_s=None,
        ge_p_gb=None, ge_p_bg=None, ge_loss_bad=None,
        outage_start_s=None, outage_end_s=None,
        rec_tau_s=None, rec_extra_latency_s=None, rec_extra_loss=None,
    )
    if scenario == "gecikme_artisi":
        p.update(ramp_start_s=float(rng.uniform(10, 25)),
                 ramp_duration_s=float(rng.uniform(15, 30)),
                 ramp_extra_s=float(rng.uniform(0.15, 0.6)))
    elif scenario == "tekil_kayip":
        p.update(loss_p=float(rng.uniform(0.03, 0.25)))
    elif scenario == "ardisik_kayip":   # Gilbert-Elliott
        p.update(ge_p_gb=float(rng.uniform(0.01, 0.04)),
                 ge_p_bg=float(rng.uniform(0.10, 0.35)),
                 ge_loss_bad=float(rng.uniform(0.7, 1.0)))
    elif scenario == "tam_kesinti":
        s = float(rng.uniform(15, 40))
        p.update(outage_start_s=s, outage_end_s=duration)
    elif scenario == "kesinti_toparlanma":
        s = float(rng.uniform(10, 35))
        p.update(outage_start_s=s, outage_end_s=s + float(rng.uniform(3, 15)),
                 rec_tau_s=float(rng.uniform(1, 4)),
                 rec_extra_latency_s=float(rng.uniform(0.05, 0.3)),
                 rec_extra_loss=float(rng.uniform(0.05, 0.3)))
    return p


def simulate_run(run_id, scenario, params, seed):
    rng = np.random.default_rng(seed)
    T, dur = SIM["packet_period_s"], SIM["run_duration_s"]
    n = int(round(dur / T))
    seq = np.arange(n)
    t = seq * T                                     # gönderici saatinde üretim zamanı = tx_ts

    extra_lat = np.zeros(n)
    loss_p = np.full(n, params["loss_p"])
    if params["ramp_start_s"] is not None:
        frac = np.clip((t - params["ramp_start_s"]) / params["ramp_duration_s"], 0, 1)
        extra_lat += params["ramp_extra_s"] * frac

    in_outage = np.zeros(n, bool)
    if params["outage_start_s"] is not None:
        in_outage = (t >= params["outage_start_s"]) & (t < params["outage_end_s"])
        if params["rec_tau_s"] is not None:
            after = t >= params["outage_end_s"]
            decay = np.exp(-(t - params["outage_end_s"]) / params["rec_tau_s"]) * after
            extra_lat += params["rec_extra_latency_s"] * decay
            loss_p = loss_p + params["rec_extra_loss"] * decay

    lost = rng.random(n) < loss_p
    if params["ge_p_gb"] is not None:
        bad = False
        u = rng.random(n); u2 = rng.random(n)
        for k in range(n):
            bad = (u[k] >= params["ge_p_bg"]) if bad else (u[k] < params["ge_p_gb"])
            if bad and u2[k] < params["ge_loss_bad"]:
                lost[k] = True

    latency = params["base_latency_s"] + extra_lat + rng.exponential(params["jitter_s"], n)
    delivered = ~lost & ~in_outage
    offset = float(rng.normal(0, SIM["clock_offset_std_s"]))
    rx_time = np.where(delivered, t + latency + offset, np.nan)   # alıcı saatinde
    # Koşu sonundan sonra varan paketler kayda girmez
    late = delivered & (rx_time > dur)
    delivered = delivered & ~late
    rx_time[late] = np.nan

    ref = pd.DataFrame(dict(run_id=run_id, scenario=scenario, seq=seq, tx_time_s=t,
                            delivered=delivered, rx_time_s=rx_time,
                            true_latency_s=np.where(delivered, latency, np.nan),
                            in_outage=in_outage))
    rx = ref.loc[delivered, ["run_id", "seq", "tx_time_s", "rx_time_s"]] \
            .rename(columns={"tx_time_s": "tx_ts_s"}).sort_values("rx_time_s")
    meta = dict(run_id=run_id, scenario=scenario, seed=int(seed), clock_offset_s=offset,
                outage_start_s=params["outage_start_s"], outage_end_s=params["outage_end_s"],
                params=json.dumps(params))
    return ref, rx, meta


def generate_all():
    ss = np.random.SeedSequence(SIM["master_seed"])
    seeds = ss.generate_state(len(SCENARIOS) * SIM["runs_per_scenario"])
    refs, rxs, metas = [], [], []
    i = 0
    for sc in SCENARIOS:
        for r in range(SIM["runs_per_scenario"]):
            seed = int(seeds[i]); i += 1
            rng = np.random.default_rng(seed + 1)
            params = sample_params(sc, rng, SIM["run_duration_s"])
            run_id = f"{sc}_{r:03d}"
            ref, rx, meta = simulate_run(run_id, sc, params, seed)
            refs.append(ref); rxs.append(rx); metas.append(meta)
    return pd.concat(refs, ignore_index=True), pd.concat(rxs, ignore_index=True), pd.DataFrame(metas)
