"""Offline acquisition checks for DMIAN 01–05 only. No fitting, downloads or absolute clocks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.task import ROOT

TRIPS = tuple(range(1, 6))
OUT = ROOT/'docs/v16/predictability'
LIMIT = 1.5


def source(base, trip, sensor):
    if trip not in TRIPS or sensor not in (1, 2, 3):
        raise ValueError('unregistered stream')
    path = base/f'{trip}-imu{sensor}.npy'
    manifest = json.loads((ROOT/'docs'/f'dm11-{trip}.json').read_text())
    key = f'test/trajectory_{trip:02d}/imu{sensor}_data.npy'
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[key]:
        raise ValueError('source mismatch')
    raw = np.load(path, allow_pickle=False)
    if (raw.ndim != 2 or raw.shape[1] != 7 or not np.isfinite(raw).all()
            or not np.all(np.diff(raw[:, -1]) > 0)):
        raise ValueError('invalid samples')
    return raw[:, -1], np.rad2deg(raw[:, 3:6])


def clock_windows(t, w):
    """Alternative RMS in (block end - 100 ms, block end], strictly for audit."""
    idx = np.arange(9, len(t), 10)
    # Subtract the first sample before time arithmetic to retain precision.
    rel = t-t[0]
    left = np.searchsorted(rel, rel[idx]-.1, side='right')
    n = idx+1-left
    rms = np.array([np.sqrt(np.square(w[i:j+1]).sum(1).mean()) for i, j in zip(left, idx)])
    # The first window can overlap the unrecorded prefix.
    incomplete = rel[idx] < .1
    rms[incomplete] = -1.
    n[incomplete] = 0
    return n, rms


def describe(metrics):
    row = {}
    for key, values in metrics.items():
        low, mid, high = np.percentile(values, (1, 50, 99))
        for label, val in zip(('p01', 'median', 'p99'), (low, mid, high)):
            row[f'{key}_{label}'] = round(float(val), 5)
    return row


def blocks(t, w):
    stop = len(t)//10 * 10
    time = t[:stop].reshape(-1, 10)
    rates = w[:stop].reshape(-1, 10, 3)
    count, alt = clock_windows(t, w)
    end, start = time[:, -1], time[:, 0]
    speed = np.sqrt(np.square(rates).sum(-1).mean(1))
    valid = count > 0
    dt = np.diff(t)*1000
    row = dict(samples=len(t), blocks=len(speed), incomplete_tail=len(t)-stop,
               dt_under_1ms=int(sum(dt < 1)), dt_over_30ms=int(sum(dt > 30)),
               checked_clock_windows=int(valid.sum()),
               count_not_10=int(np.sum(count[valid] != 10)),
               limit_changed=int(np.sum((speed[valid] <= LIMIT) != (alt[valid] <= LIMIT))))
    row.update(describe(dict(dt_ms=dt, period_ms=np.diff(end)*1000, span_ms=(end-start)*1000,
                             count_100ms=count[valid])))
    return dict(end=end, start=start, center=time.mean(1), g=rates.mean(1).astype('f'),
                speed=speed, count=count.astype(np.int16), alt=alt), row


def align(primary, secondary):
    """Exact V1.4 audit convention. Nearest center, prefer later on tie, at most 60 ms."""
    t, x = primary['center'], secondary['center']
    right = np.searchsorted(x, t).clip(1, len(x)-1)
    where = right-(np.abs(x[right-1]-t) < np.abs(x[right]-t))
    skew = x[where]-t
    valid = np.abs(skew) <= .06
    return np.where(valid, secondary['speed'][where], -1.), skew*1000


def build(base, out):
    out.mkdir(exist_ok=True, parents=True)
    arrays, table = {}, []
    for trip in TRIPS:
        sensors = []
        for sensor in (1, 2, 3):
            data, metrics = blocks(*source(base, trip, sensor))
            sensors.append(data)
            table.append(dict(trip=trip, imu=sensor, **metrics))
        primary = sensors[0]
        for i, values in enumerate(sensors[1:], 2):
            primary[f'imu{i}'], primary[f'skew{i}'] = align(primary, values)
        # No absolute clock or coordinate leaves this function.
        origin = primary['start'][0]
        for key in ('start', 'end'):
            primary[key] = primary[key]-origin
        arrays.update({f'{trip}_{k}': v for k, v in primary.items() if k != 'center'})
    with (out/'timing.csv').open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(table[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    np.savez_compressed(out/'blocks.npz', **arrays)
    print('Timing rows', len(table), 'derived bytes', (out/'blocks.npz').stat().st_size)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    build(args.cache, args.out)
