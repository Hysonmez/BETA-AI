"""Read a .phr file written by o1/imu_record.c.

    from read_record import read_phr
    h, t, acc, gyr, temp = read_phr("kayit.phr")   # header dict, seconds from start, m/s^2, rad/s, degC

    python read_record.py kayit.phr      # prints a short check: rate, gaps, mean |a|, strongest spectral peaks
"""
from __future__ import annotations

import json
import sys

import numpy as np

REC = np.dtype([("t_ns", "<i8"), ("raw", "<i2", (7,))])


def read_phr(path: str):
    with open(path, "rb") as f:
        header = json.loads(f.readline().decode())
        if header.get("format") != "PHR1":
            raise ValueError(f"{path}: not a PHR1 file")
        data = np.frombuffer(f.read(), dtype=REC)
    header["t0_ns"] = int(data["t_ns"][0])          # CLOCK_MONOTONIC of the first sample (to align motor_run logs)
    t = (data["t_ns"] - data["t_ns"][0]) * 1e-9
    raw = data["raw"].astype(np.float64)
    acc = raw[:, 0:3] * header["acc_scale_m_s2_per_lsb"]
    gyr = raw[:, 3:6] * header["gyro_scale_rad_s_per_lsb"]
    temp = raw[:, 6] / 333.87 + 21.0
    return header, t, acc, gyr, temp


def main() -> None:
    h, t, acc, gyr, temp = read_phr(sys.argv[1])
    dt = np.diff(t)
    print(f"label: {h['label']!r}  samples {len(t)}  duration {t[-1]:.2f} s  rate {1 / np.median(dt):.1f} Hz "
          f"(chip {h['odr_hz']:.1f})  gaps>1.5T {int(np.sum(dt > 1.5 / h['odr_hz']))}  max dt {dt.max() * 1e3:.2f} ms")
    print(f"|a| mean {np.linalg.norm(acc, axis=1).mean():.3f} m/s^2   gyro mean {gyr.mean(0).round(4)} rad/s   "
          f"temp {temp.mean():.1f} C")
    fs = h["odr_hz"]
    x = acc - acc.mean(0)                     # per axis: the norm of a signed signal would double its frequencies
    f = np.fft.rfftfreq(len(x), 1 / fs)
    p = (np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2).sum(1)
    m = f > 20
    top = np.argsort(p[m])[-5:][::-1]
    print("strongest peaks above 20 Hz:", ", ".join(f"{f[m][i]:.1f} Hz" for i in top))


if __name__ == "__main__":
    main()
