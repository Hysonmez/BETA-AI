"""Alıcı kaydından öznitelik, referans kaydından etiket üretimi.

Öznitelikler: yalnızca receiver_log + LinkFeatureExtractor (karar anına kadar).
Etiketler   : yalnızca reference_log + runs_meta (model girdisine girmez).
"""
import numpy as np
import pandas as pd

from .config import SIM, FEAT, LABEL
from .features import LinkFeatureExtractor, FEATURE_NAMES


def decision_times():
    return np.arange(FEAT["first_decision_s"], SIM["run_duration_s"] + 1e-9, FEAT["decision_period_s"])


def features_for_run(rx_run):
    fx = LinkFeatureExtractor(SIM["packet_period_s"], FEAT["window_s"], FEAT["short_window_s"],
                              FEAT["lat_fill_s"], FEAT["jitter_fill_s"], FEAT["age_clip_s"])
    rx_run = rx_run.sort_values("rx_time_s")
    seq, tx, rt = rx_run["seq"].to_numpy(), rx_run["tx_ts_s"].to_numpy(), rx_run["rx_time_s"].to_numpy()
    i, rows = 0, []
    for t in decision_times():                      # alıcı saatinde karar anı
        while i < len(rt) and rt[i] <= t:
            fx.on_packet(seq[i], tx[i], rt[i]); i += 1
        rows.append(fx.features(t))
    return np.vstack(rows)


def labels_for_run(ref_run, meta_row):
    """Gerçek (verici) zamanda etiket. Ufuk içinde üretilen paketlerin NİHAİ akıbetine bakar."""
    t_true = decision_times() - meta_row["clock_offset_s"]
    gen = ref_run["tx_time_s"].to_numpy()
    lat = ref_run["true_latency_s"].to_numpy()
    dl = ref_run["delivered"].to_numpy()
    fresh = dl & (lat <= LABEL["fresh_latency_s"])
    usable = dl & (lat <= LABEL["usable_latency_s"])
    H = LABEL["horizon_s"]
    os_, oe = meta_row["outage_start_s"], meta_row["outage_end_s"]
    labels, fr, ur = [], [], []
    for t in t_true:
        m = (gen > t - H) & (gen <= t)
        f = fresh[m].mean() if m.any() else 0.0
        u = usable[m].mean() if m.any() else 0.0
        outage = (not pd.isna(os_)) and (os_ <= t < oe)
        if outage or u < LABEL["unusable_max_usable_ratio"]:
            y = 2
        elif f >= LABEL["healthy_min_fresh_ratio"]:
            y = 0
        else:
            y = 1
        labels.append(y); fr.append(f); ur.append(u)
    return np.array(labels), t_true, np.array(fr), np.array(ur)


def build_dataset(ref, rx, meta):
    out = []
    rx_g = dict(tuple(rx.groupby("run_id")))
    ref_g = dict(tuple(ref.groupby("run_id")))
    for _, m in meta.iterrows():
        rid = m["run_id"]
        X = features_for_run(rx_g.get(rid, rx.iloc[0:0]))
        y, t_true, fr, ur = labels_for_run(ref_g[rid], m)
        d = pd.DataFrame(X, columns=FEATURE_NAMES)
        d.insert(0, "t_decision_s", decision_times())
        d.insert(0, "run_id", rid)
        d["label"] = y
        # Aşağıdaki sütunlar YALNIZCA değerlendirme içindir, model girdisi değildir:
        d["_t_true_s"] = t_true
        d["_ref_fresh_ratio"] = fr
        d["_ref_usable_ratio"] = ur
        out.append(d)
    return pd.concat(out, ignore_index=True)
