"""Offline sensor-chain control. Reads existing caches, never downloads or exports raw streams."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.task import ROOT
from .eval14 import datasets
from .fetch11 import partition
from .mito14 import angles, body_rate, extract, process

OUT = ROOT / 'docs/v16/mito'
GROUPS = ('fresh', 'prior')
STAGES = ('clock', 'rounded', 'shift1', 'shift2')
PAD = 2  # two observed samples prior to the 31-bin request, for clock-straddling rates


def integrate(gyro):
    """Accumulate body increments as unit quaternions. Input (N,T,3) deg/s, samples 10 ms apart.

    Returns Z-Y-X angles in degrees at edges 0..T. Initial orientation is identity.
    The sample ending at tick k is a constant body rate over (k-1, k].
    """
    u = np.deg2rad(np.asarray(gyro, dtype=np.float64)) * .005
    if u.ndim != 3 or u.shape[-1] != 3 or not np.isfinite(u).all():
        raise ValueError('gyro shape or values')
    half = np.linalg.norm(u, axis=2, keepdims=True)
    dq = np.concatenate((np.cos(half), np.sinc(half/np.pi) * u), axis=2)
    q = np.zeros((len(u), u.shape[1]+1, 4))
    q[:, 0, 0] = 1.
    for j in range(u.shape[1]):
        w, x, y, z = q[:, j].T
        a, b, c, d = dq[:, j].T
        q[:, j+1] = np.column_stack((
            w*a-x*b-y*c-z*d, w*b+x*a+y*d-z*c, w*c-x*d+y*a+z*b, w*d+x*c-y*b+z*a))
    np.testing.assert_allclose(np.sum(q*q, axis=2), 1., atol=1e-11, rtol=0)
    w, x, y, z = np.moveaxis(q, 2, 0)
    yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    pitch = np.arcsin(np.clip(2*(w*y-z*x), -1, 1))
    roll = np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y))
    return np.rad2deg(np.stack((yaw, pitch, roll), 2))


def clocks(archive, arrays):
    """Read only valid MITO relative sample schedules, keeping their true phase."""
    result = []
    for tag, raw in extract(archive):
        original, _ = process(raw)
        with np.load(ROOT/'data/mito14'/f'{tag}.npz', allow_pickle=False) as z:
            for field, value in original.items():
                np.testing.assert_array_equal(value, z[field])
        # Verify the lexical precision of parseable attitude records.
        digits = [tuple(len(col.partition(b'.')[2]) for col in line.split(b',')[1:])
                  for line in raw.splitlines() if line.startswith(b'$PRDID,')]
        if digits.count((2, 2, 2)) < .999*len(digits):
            raise ValueError('unexpected PRDID precision')
        clock, angles_deg = angles(raw)
        clock -= clock[clock >= 0][0]
        weighted = []
        for i, start in enumerate((original['ix'] - 19)*10):
            ii = np.flatnonzero((clock[1:] > start) & (clock[1:] <= start+310))
            full = np.r_[ii[0], ii+1]
            if not np.all(np.diff(full) == 1) or not np.isfinite(angles_deg[full]).all():
                raise ValueError('missing source angles')
            ticks = clock[full] - start
            a = angles_deg[full]
            g, y = bins(a, ticks, weighted=False)
            np.testing.assert_array_equal(g, original['g'][i])
            np.testing.assert_array_equal(y, original['speed'][i])
            weighted.append(bins(a, ticks, weighted=True))
            result.append(ticks)
        prefix = f'mito_{tag}_'
        arrays[prefix+'weighted_g'] = np.stack([v[0] for v in weighted])
        arrays[prefix+'weighted_y'] = np.stack([v[1] for v in weighted])
        arrays[prefix+'ix'] = original['ix']
    if len(result) != 535:
        raise ValueError('unexpected MITO count')
    return result


def validate_ticks(ticks):
    if (ticks.ndim != 1 or len(ticks) < 2 or ticks.dtype.kind not in 'iu'
            or ticks[0] not in range(-PAD, 1) or ticks[1] <= 0 or ticks[-1] > 310
            or np.any(np.diff(ticks) < 1) or np.any(np.diff(ticks) > 4)):
        raise ValueError('invalid timestamp sequence')
    # The interval (a,b] belongs to the bin ending at the first 100 ms edge >= b.
    index = (ticks[1:]-1)//10
    count = np.bincount(index, minlength=31)
    if np.any((count < 3) | (count > 6)):
        raise ValueError('invalid samples per block')
    return index, count


def recover(edge_angles, ticks, rounded):
    """Apply the same right-sided attitude differentiation and binning as MITO V1.4."""
    if edge_angles.shape != (311+PAD, 3) or not np.isfinite(edge_angles).all():
        raise ValueError('orientation shape or values')
    validate_ticks(ticks)
    a = edge_angles[ticks+PAD]
    if rounded:
        a = np.round(a, decimals=2)
    return bins(a, ticks, weighted=False)


def bins(a, ticks, weighted):
    """Rates ending at each edge, with equal or duration-based weights."""
    index, count = validate_ticks(ticks)
    dt = np.diff(ticks)*.01
    rates = body_rate(a, dt)
    weights = dt if weighted else np.ones_like(dt)
    total = np.bincount(index, weights=weights, minlength=31) if weighted else count
    mean = np.stack([np.bincount(index, weights=c*weights, minlength=31)/total for c in rates.T], 1)
    rms = np.sqrt(np.bincount(index, weights=(rates*rates).sum(1)*weights, minlength=31)/total)
    return mean[:29].astype('f'), rms[21:].astype('f')


def source(base, group, key):
    if group == 'fresh':
        meta = json.loads((ROOT/'docs/v14/sources.json').read_text())
        expected = next(row['sha256'] for row in meta if row['key'] == key)
        raw = (base/'bahrirota-stabil-v14/lab/training-run'/f'new-{key}.raw').read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError('CANOE checksum')
        a = np.loadtxt(raw.splitlines()[1:-1], delimiter=',', usecols=(0, 1, 2, 3))
        t, g = (a[:, 0]-a[0, 0])/1e6, np.rad2deg(a[:, 1:])
    elif group == 'prior':
        i = int(key[-2:])
        path = base/'bahrirota-stabil-v11/STABIL/run/dmian'/f'{i}-imu1.npy'
        meta = json.loads((ROOT/'docs'/f'dm11-{i}.json').read_text())
        expected = meta[f'{partition(i)}/trajectory_{i:02d}/imu1_data.npy']
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('DMIAN checksum')
        a = np.load(path, allow_pickle=False)
        t, g = a[:, -1]-a[0, -1], np.rad2deg(a[:, 3:6])
    else:
        raise ValueError('unknown source')
    if np.any(np.diff(t) <= 0) or not np.isfinite(t).all() or not np.isfinite(g).all():
        raise ValueError('invalid input')
    return t, g


def build(base, out):
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    pool = clocks(base/'bahrirota-stabil-v14/lab/mito-bundle.zip', arrays)
    profile = {'windows': len(pool), 'timestamp_steps_cs': {}, 'checks': []}
    steps, counts = np.unique(np.concatenate([np.diff(w) for w in pool]), return_counts=True)
    profile['timestamp_steps_cs'] = dict(zip(map(str, steps), map(int, counts)))
    for group in GROUPS:
        offset = 0
        for key, ix, native_g, native_y, _ in datasets(group):
            t, rates = source(base, group, key)
            times = (ix[:, None]-19)*10 + np.arange(-PAD, 310)
            # For the first request, only choose a clock that starts exactly at zero.
            gyro = rates[np.maximum(times, 0)].copy()
            gyro[times < 0] = 0.
            z = gyro[:, PAD:].reshape(len(ix), 31, 10, 3)
            np.testing.assert_allclose(z.mean(2)[:, :29], native_g, atol=1e-5, rtol=0)
            np.testing.assert_allclose(np.sqrt((z*z).sum(3).mean(2))[:, 21:], native_y, atol=1e-5, rtol=0)
            edge = integrate(gyro)
            # Round trip in the absence of decimation or quantization.
            err = max(np.max(abs(body_rate(a, np.full(len(a)-1, .01))-v))
                      for a, v in zip(edge, gyro))
            if err > 1e-8:
                raise ValueError('integration round trip')
            stats = dict(group=group, key=key, n=len(ix), max_round_trip_dps=float(err),
                         dt_ms=np.round(np.quantile(np.diff(t)*1000, [.01, .5, .99]), 6).tolist(),
                         max_span_error_ms=float(abs(t[times[:, -1]]-t[times[:, PAD]]-3.09).max()*1000))
            profile['checks'].append(stats)
            for mode, shift in zip(STAGES, (0, 0, len(pool)//3, len(pool)*2//3)):
                schedules = (np.arange(len(ix))+offset+shift) % len(pool)
                for i in np.flatnonzero(times[:, 0] < 0):
                    # Swap within the same voyage so a boundary correction never drops a schedule.
                    valid = next(j for j in range(i, len(ix)) if pool[schedules[j]][0] == 0)
                    schedules[i], schedules[valid] = schedules[valid], schedules[i]
                pairs = [recover(a, pool[j], mode != 'clock') for a, j in zip(edge, schedules)]
                prefix = f'{group}_{key}_{mode}_'
                arrays[prefix+'g'] = np.stack([v[0] for v in pairs])
                arrays[prefix+'y'] = np.stack([v[1] for v in pairs])
                arrays[prefix+'schedule'] = schedules.astype(np.int16)
            arrays[f'{group}_{key}_ix'] = ix
            offset += len(ix)
    np.savez_compressed(out/'chains.npz', **arrays)
    (out/'build.json').write_text(json.dumps(profile, indent=2, allow_nan=False)+'\n')
    print('MITO schedules', len(pool), 'CANOE + DMIAN requests', sum(s['n'] for s in profile['checks']),
          'derived bytes', (out/'chains.npz').stat().st_size)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path, help='parent folder of the local caches')
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    build(args.base, args.out)
