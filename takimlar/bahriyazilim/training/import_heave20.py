"""Build train-only 100 Hz IMU segments from the original Mendeley dataset ZIP.

Sun, Wang & Zhao, https://doi.org/10.17632/wv5bwx694m.1 (CC BY 4.0).
python3 -m training.import_heave20 RFGO-DIMW-Shipborne-Heave-Dataset.zip new_dir

Never load positioning or labels. Only the open-sea run passes the unit audit.
"""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .import_voyage20 import digest

SHA256 = "99e90df2b2ed602e288d7eb2561bff27c78f4a30a78c800d0701b7f33a459983"
PREFIX = "RFGO-DIMW-Shipborne-Heave-Dataset/"
TRIALS = (
    "scenario_1_2_calm_water_and_artificial_wake/imu/scenario12_i300a_imu_gpst_100hz.txt",
    "scenario_3_open_sea_swell/imu/scenario3_hg4930c_imu_gpst_100hz.txt",
)
COLUMNS = "gps_sow_s gyro_x_deg_s gyro_y_deg_s gyro_z_deg_s acc_x_m_s2 acc_y_m_s2 acc_z_m_s2"


def inclination_check(t, values, width=200):
    """Order-of-magnitude check only. Acceleration is not a pure gravity signal."""
    def smooth(a):
        s = np.vstack((np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)))
        return (s[width:] - s[:-width]) / width
    gyro, acc = values[:, :3], values[:, 3:]
    dt = np.diff(t)[:, None] * 1.e-9
    integrated = np.cumsum(.5 * (gyro[:-1] + gyro[1:]) * dt, axis=0)
    g = smooth(np.vstack((np.zeros((1, 3)), integrated)))
    a = smooth(acc)
    tilt = np.rad2deg(np.arctan2(np.c_[a[:, 1], -a[:, 0]], a[:, 2, None]))
    k = np.arange(0, len(t)-2*width, width)
    delta = g[k+width, :2] - g[k, :2]
    slope = ((tilt[k+width] - tilt[k]) * delta).sum(0) / np.square(delta).sum(0)
    return slope.tolist()


def build(source, dest):
    if digest(source) != SHA256:
        raise ValueError("expected original version 1 RFGO-DIMW-Shipborne-Heave-Dataset.zip")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    logs, fit = [], {}
    with ZipFile(source) as z:
        for trial in TRIALS:
            with z.open(PREFIX + trial) as f:
                if f.readline().decode("ascii").strip() != COLUMNS:
                    raise ValueError("unexpected source header")
                data = np.loadtxt(f)
            if data.shape[1] != 7 or not np.isfinite(data).all():
                raise ValueError("invalid source")
            micros = np.rint(data[:, 0] * 1.e6).astype(np.int64)
            t = (micros - micros[0]) * 1000
            dt = np.diff(t)
            if np.any(dt <= 0):
                raise ValueError("nonmonotonic clock")
            x = data[:, 1:]
            peak = float(np.abs(x[:, :3]).max())
            slopes = inclination_check(t, x)
            log = dict(source=trial, rows=len(t), peak_axis=peak,
                       minimum_step_ns=int(dt.min()), maximum_step_ns=int(dt.max()),
                       tilt_vs_integrated_rate_2s=slopes, files=[])
            logs.append(log)
            if trial == TRIALS[0]:
                log["excluded"] = ("I300A. The header indicates degrees/s but companion metadata "
                    "indicate radians/s. Integrated rates vs tilt suggest a different scale. "
                    "Calm and artificial wake share this one record, excluded in full.")
                continue
            # A conversion from radians would exceed the published instrument range.
            if not (np.rad2deg(peak) > 325 >= peak and .1 < min(slopes) <= max(slopes) < 5):
                raise ValueError("unresolved rate scale")
            log["reason"] = ("HG4930C. Use the measurement table and DATA_DESCRIPTION header in "
                "degrees/s. The companion metadata say rad/s, which would imply a peak outside "
                "the same metadata's ±325 deg/s instrument range. The tilt cross-check supports "
                "the order of magnitude only. Units not independently certified.")
            log["peak_if_rad_s_deg_s"] = float(np.rad2deg(peak))
            cuts = np.r_[0, 1 + np.flatnonzero((dt < 5_000_000) | (dt > 15_000_000)), len(t)]
            for begin, end in zip(cuts[:-1].tolist(), cuts[1:].tolist()):
                if end-begin < 300:
                    continue
                filename = f"sea{len(fit)+1:02d}.npz"
                np.savez_compressed(dest / filename, t_ns=t[begin:end] - t[begin],
                                    x=x[begin:end].astype("<f4"))
                fit[filename] = digest(dest / filename)
                log["files"].append(dict(file=filename, start=begin, stop=end, rows=end-begin,
                                         sha256=fit[filename]))
            log["retained"] = sum(row["rows"] for row in log["files"])
            log["short_segment_rows_excluded"] = len(t) - log["retained"]
    manifest = dict(role="training_only", source="https://doi.org/10.17632/wv5bwx694m.1",
        authors=["Pengfei Sun", "Shengli Wang", "Ranshuo Zhao"], publisher="Mendeley Data, 2026",
        title="Shipborne Heave Measurement Dataset for Multi Antenna GNSS and IMU Fusion",
        license="https://creativecommons.org/licenses/by/4.0/", source_sha256=SHA256,
        changes=("Read IMU channels only. Times in relative nanoseconds. Angular rates in deg/s "
                 "and acceleration in m/s² in original RFU axes. No interpolation. Split steps "
                 "outside 5–15 ms and exclude fragments shorter than 300 samples. The retained "
                 "files all belong to a single open-sea run. No GNSS or heave fields retained."),
        trials=logs)
    for file, record in (("manifest.json", manifest), ("fit.json", fit)):
        (dest / file).write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
                                 + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    report = build(args.archive, args.destination)
    print(report["trials"][1]["retained"], "samples from one trial for training only")
