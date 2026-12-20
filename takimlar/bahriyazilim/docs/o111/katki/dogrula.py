"""Recompute the experiment and audit its decision stream. No new training."""
import argparse
import csv
import gzip
from itertools import groupby
from pathlib import Path
import sys
import tempfile

import numpy as np

import katki as k


def check_csv(path):
    counts = {'main': 0, 'fresh': 0}
    previous = {}
    with gzip.open(path, 'rt', encoding='utf-8') as file:
        def key(r):
            return r['group'], r['segment'], int(r['index'])
        for (group, segment, ix), rows in groupby(csv.DictReader(file), key):
            arms = {r['method']: r for r in rows}
            k.check(tuple(arms) == k.METHODS, 'unpaired sample')
            counts[group] += 1
            prev_slot, count = previous.get((group, segment), (3, 0))
            k.check(ix == count, 'out of sequence')
            k.check(int(arms['first']['slot']) == 0 and int(arms['fixed3']['slot']) == 3, 'fixed arms')
            k.check(int(arms['previous']['slot']) == prev_slot, 'lag control changed')
            previous[group, segment] = int(arms['gru']['slot']), count + 1
            shared = {}
            for r in arms.values():
                slot = int(r['slot'])
                k.check(0 <= slot <= 9, 'invalid slot')
                same = tuple(r[name] for name in ('selected_rms','delay_ms','gru_estimate','last_norm'))
                k.check(same == shared.setdefault(slot, same), 'same window disagrees')
                k.check(int(r['gru_yes']) == (float(r['gru_upper']) <= k.LIMIT), 'confidence')
                k.check(int(r['last_yes']) == (float(r['last_norm']) <= k.LIMIT), 'last observation')
    k.check(counts == {'main': 3286, 'fresh': 481}, 'unpaired cohorts')
    return counts


def prefix_test(root):
    """Arbitrarily perturb unseen gyro values while preserving committed prefixes."""
    from src import evaluate10 as ev
    test = k.Contest(root)
    gyro = ev.segment(root/'test-seti', ev.UNSEEN[0])[2]
    rng = np.random.default_rng(44221)
    samples = 0
    for g in gyro[:16]:
        test.reset()
        actual = test.decide(g[j:j+20].copy() for j in range(10))
        for j in range(9):
            permuted = g.copy()
            permuted[j+20:] = rng.normal(0, 6, size=(9-j, 3))
            test.reset()
            counterfactual = test.decide(permuted[t:t+20].copy() for t in range(10))
            for method, result in actual.items():
                if result[0] <= j:
                    k.check(result == counterfactual[method], 'changed past ' + method)
                    samples += 1
                else:
                    k.check(counterfactual[method][0] > j, 'timing leak')
    return samples


def main(root, saved):
    sys.path.insert(0, str(root))
    counts = check_csv(saved/'paired.csv.gz')
    k.check(k.read(saved/'input_manifest.json') == k.inputs(root), 'unmatched source manifest')
    print('Paired cohorts', counts, 'prefix checks', prefix_test(root), flush=True)
    with tempfile.TemporaryDirectory(dir=k.HERE) as temporary:
        new = Path(temporary)/'results'
        k.main(root, new)
        for name in ('input_manifest.json', 'by_voyage.json', 'summary.json', 'paired.csv.gz'):
            k.check(k.sha(new/name) == k.sha(saved/name), 'different output ' + name)
            print(name, k.sha(saved/name))
    print('All four outputs reproduced byte for byte.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=k.HERE.parents[2]/'takimlar'/'bahriyazilim')
    p.add_argument('--saved', type=Path, default=k.HERE/'sonuc')
    a = p.parse_args()
    main(a.root.resolve(), a.saved.resolve())
