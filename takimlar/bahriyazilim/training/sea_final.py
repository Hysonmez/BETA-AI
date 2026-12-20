"""Rebuild the external GX-MTI motion excerpt from the public source CSV.

This utility checks the nominal time grid, not a hardware clock. No trained
model or STABIL results are loaded. Only relative time and six axes leave QA.
"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np

REPO = "https://huggingface.co/datasets/jclboeng/underwater-img-imu-sonar-datasets"
REVISION = "96385ed27da0eb6802a0538cf47de1da04e755d8"
CSV = "6-3号imu数据/gxmti2024-6-3-14-36-1.csv"
URL = f"{REPO}/resolve/{REVISION}/{quote(CSV)}"
SOURCE_SHA = "97dea83fa98f76b51a4177628fbb0b79d811b2b58ff6e6d1aff2ebee1d9f708d"
CHANNELS = [6, 7, 5, 8, 9, 10]  # p, q, r, ax, ay, az


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def qa(a):
    if a.shape != (1397052, 15) or not np.isfinite(a).all():
        raise ValueError("unexpected shape or nonfinite values")
    ticks = np.arange(1, len(a) + 1, dtype=np.int64)
    if not np.array_equal(a[:, 0], ticks % 2):
        raise ValueError("unexpected alternating read flag")
    t = np.rint(a[:, 1] * 1e9).astype(np.int64)
    if not np.array_equal(t, ticks * 2500000):
        raise ValueError("missing or irregular nominal sample tick")
    # An angle check estimates scale, never the inference labels. Euler
    # rates and body rates are not identical under three-dimensional motion.
    gap = 40
    angles = np.rad2deg(np.unwrap(np.deg2rad(a[::gap, [3, 4, 2]]), axis=0))
    rates = np.diff(angles, axis=0) * (400 / gap)
    observed = a[:len(rates) * gap, CHANNELS[:3]].reshape(-1, gap, 3).mean(1)
    cor = np.corrcoef(np.hstack([observed, rates]).T)[:3, 3:].diagonal()
    repeated = np.flatnonzero((np.diff(a[:, 5:11], axis=0) == 0).all(axis=1))
    run = np.diff(np.r_[0, np.flatnonzero(np.diff(repeated) > 1) + 1, len(repeated)])
    return t, {
        "repeated_six_axis_adjacent_pairs": int(len(repeated)),
        "longest_identical_run_rows": int(run.max() + 1),
        "pwm_column_transition_counts": np.count_nonzero(np.diff(a[:, 11:15], axis=0), axis=0).tolist(),
        "median_acceleration_norm": round(float(np.median(np.linalg.norm(a[:, 8:11], axis=1))), 6),
        "euler_derivative_vs_body_correlation_100ms_roll_pitch_yaw": cor.round(6).tolist(),
        "gyro_q_sd_over_pitch_deg_per_s_sd": round(float(observed[:, 1].std() / rates[:, 1].std()), 6),
    }


def extract(source, out):
    if sha(source) != SOURCE_SHA:
        raise ValueError("source differs from the pinned public CSV")
    a = np.loadtxt(source, skiprows=1, usecols=range(15), delimiter=",")
    ticks, checks = qa(a)
    # End of each group determines availability. No padding or interpolation.
    t = ticks[3::4] - ticks[3]
    x = a[:, CHANNELS].reshape(-1, 4, 6).mean(1).astype("<f4")
    t = t.astype("<i8")
    checks["repeated_100hz_adjacent_pairs"] = int((np.diff(x, axis=0) == 0).all(axis=1).sum())
    out.mkdir(exist_ok=False, parents=True)
    path = out / "gxmti.npz"
    np.savez_compressed(path, t=t, x=x)
    meta = {
        "source": "jclboeng / underwater-img-imu-sonar-datasets",
        "revision": REVISION, "url": URL, "sha256_csv": SOURCE_SHA,
        "license": "Apache-2.0", "license_record": f"{REPO}/blob/{REVISION}/README.md",
        "role": "external_sensitivity_only_underwater_nominal_clock",
        "platform": "unidentified underwater setup, operating conditions unknown",
        "raw_rows": len(a), "raw_nominal_hz": 400, "aggregated_hz": 100,
        "time_basis": "GX_cout_time*Time_cap_GX, counter with 2.5 ms nominal step, not hardware time",
        "changes": "Four consecutive rows averaged, no overlap. Nanoseconds from first averaged sample end. Gyroscope reordered to p,q,r. No Euler, PWM, location, images or absolute time exported.",
        "channel_order": ["p", "q", "r", "ax", "ay", "az"],
        "assumed_units": ["deg/s", "deg/s", "deg/s", "m/s^2", "m/s^2", "m/s^2"],
        "rows": len(t), "nominal_span_s": round(int(t[-1]) / 1e9, 6), "qa": checks,
        "motion_sha256": hashlib.sha256(t.tobytes() + x.tobytes()).hexdigest(),
        "sha256": sha(path),
    }
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("new_directory", type=Path)
    args = p.parse_args()
    print(extract(args.csv, args.new_directory)["motion_sha256"])
