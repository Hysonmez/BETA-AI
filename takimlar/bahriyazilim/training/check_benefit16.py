"""Replay frozen policies on the DVL quality package. Offline, no training or board."""
import argparse
from bisect import bisect_right
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np

from .benefit16 import DOC, require, TRIPS, MODELS, CLOCK_MS, raw, load_motion, read_matrix
from .benefit16_report import produce


def verify(actual, expected, key=''):
    if isinstance(expected, dict):
        require(isinstance(actual,dict) and actual.keys() == expected.keys(), key)
        for name, value in expected.items():
            verify(actual[name], value, key+'/'+name)
    elif isinstance(expected, list):
        require(isinstance(actual,list) and len(actual) == len(expected), key)
        for i, value in enumerate(expected):
            verify(actual[i], value, f'{key}/{i}')
    elif isinstance(expected, float):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10, err_msg=key)
    else:
        require(actual == expected, key)


def equal_csv(actual, expected):
    with actual.open() as a, expected.open() as b:
        current, old = list(csv.DictReader(a)), list(csv.DictReader(b))
    require(len(current) == len(old), expected.name)
    for n, pair in enumerate(zip(current, old)):
        r, s = pair
        require(r.keys() == s.keys(), expected.name)
        for k in r:
            if r[k] != s[k]:
                try:
                    np.testing.assert_allclose(float(r[k]), float(s[k]), rtol=0, atol=1e-10)
                except (ValueError,AssertionError) as e:
                    raise ValueError((expected.name,n,k)) from e


def direct_audit(store, folder=DOC):
    """Separate scalar clock check using bisection and per-axis numpy interpolation."""
    data = read_matrix(folder/'forward.npz')
    count = 0
    residual = 0.
    for i in TRIPS:
        imu = raw(store, i, 'imu1')
        dvl = raw(store, i, 'dvl')
        gt = raw(store, i, 'ground_truth')
        ix, _, _ = load_motion(i)
        dvl_time = dvl[:,-1].tolist()
        imu_time = imu[:,-1].tolist()
        for row, t in zip(np.flatnonzero(data['trip'] == i), ix):
            for j in range(10):
                start = imu[(t+1)*10-1, -1]
                cutoff = imu[(t+j+2)*10-1, -1]
                k = bisect_right(dvl_time, cutoff)
                require(0 < k < len(dvl_time), 'missing packet')
                stamp = dvl_time[k]
                require(dvl_time[k-1] <= cutoff < stamp, 'non-forward packet')
                require(abs(data['packet'][row,j]-(stamp-start)) < 1e-9, 'timestamp')
                last = bisect_right(imu_time, stamp)
                x = imu[last-10:last,3:6]
                value = np.sqrt(np.sum(np.square(np.rad2deg(x)))/10)
                require(abs(value-data['packet_rms'][row,j]) < 1e-9, 'RMS mismatch')
                for z, offset in enumerate(CLOCK_MS):
                    when = stamp+offset*.001
                    vel = np.array([np.interp(when, gt[:,-1], gt[:,axis]) for axis in (0,1)])
                    error = float(np.linalg.norm(dvl[k,:2]-vel))
                    residual = max(residual, abs(data['error'][row,j,z]-error))
                    count += 1
    require(count == 17750 and residual < 1e-9, 'raw interpolation check')
    print('Direct DVL audit OK:', count, 'matched errors, maximum difference', residual)


def check(folder=DOC):
    expected = json.loads((folder/'summary.json').read_text())
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        produce(folder/'forward.npz',out)
        verify(json.loads((out/'summary.json').read_text()), expected)
        for name in ('primary','voyages','requests','diagnostics','head_to_head',
                     'shuffle','sensitivity','availability'):
            equal_csv(out/f'{name}.csv',folder/f'{name}.csv')
    with (folder/'requests.csv').open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 355*3, 'missing requests')
    for row in rows:
        require(int(row['voyage']) in TRIPS and row['method'] in ('first',*MODELS), 'scope')
        require(float(row['commit_ms']) < float(row['prep_end_ms']) < float(row['packet_ms']),
                'non-forward match')
    print('DVL first-packet check OK: 355 requests, 710 frozen model decisions, 8 matching CSVs.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=DOC)
    p.add_argument('--store', type=Path, help='Optionally cross-check all labels from a local raw cache')
    opts = p.parse_args()
    check(opts.folder)
    if opts.store is not None:
        direct_audit(opts.store,opts.folder)
