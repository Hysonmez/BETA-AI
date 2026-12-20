"""Exact-duplicate diagnostic only. Identity and time gaps remain the primary tests."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from training.blind17 import streams, GROUPS
from training.source17 import follow


def fitted_sources():
    for k in range(4):
        with np.load(ROOT / f'data/gyro{k}.npz', allow_pickle=False) as f:
            yield 'Pohang',f['gyro']
    for k in range(6,12):
        with np.load(ROOT / f'data/cal12-{k}.npz', allow_pickle=False) as f:
            h = f['h']
            yield 'DMIAN', h[:,:15].reshape(-1,5,3).mean(1)
    for part in ('fit','dev'):
        for _, _, g, _ in follow(part):
            yield 'CANOE',g


def encoded_windows(g):
    g = np.array(g, dtype='<f4', order='C', copy=True)
    g[g == 0.] = 0.
    for i in range(len(g)-19):
        yield g[i:i+20].tobytes()


def report():
    past = set()
    total = Counter()
    for family, g in fitted_sources():
        total[family] += len(g)-19
        past.update(encoded_windows(g))
    result = {'scanned_windows':dict(total), 'distinct':len(past)}
    for group in GROUPS:
        test = Counter(v for _, _, m, _, _ in streams(group) for g in m
                       for v in encoded_windows(g))
        result[group] = dict(scanned=sum(test.values()), distinct=len(test),
                             matched=sum(test[key] for key in past.intersection(test)))
    return result


if __name__ == '__main__':
    info = report()
    print(json.dumps(info, indent=2))
    if any(info[key]['matched'] for key in GROUPS):
        raise SystemExit('exact overlap detected')
