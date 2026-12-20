"""Audit nested DVL replay and test sensitivity to a relative reference-clock shift."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

import numpy as np

from src.quality11 import ROOT
from . import buffers11
from .dmfetch09 import REV
from .doppler16 import (DEV, GATES, METHODS, OFFSETS, PAIRS, PREVIOUS, REPORT, SEEDS,
                        TRIALS, fit_ids, labels, load_trip, original_windows, read, summary)


def leakage_check(store):
    """Count exact cross-voyage duplicates and time overlaps. Store no raw arrays."""
    signatures = {}
    ranges = {}
    singles = 0
    count = 0
    min_stride = float('inf')
    for i in DEV:
        windows = original_windows(store, i)
        last_end = -np.inf
        for k, row in windows.items():
            if row is None:
                continue
            t, velocity, gyro, y = row
            if (y < 0).any():
                continue
            first = k + float(t[0])
            if first <= last_end:
                raise ValueError('Overlapping acquisition windows.')
            min_stride = min(min_stride, first-last_end)
            last_end = k + float(t[-1])
            signature = hashlib.sha256(velocity.tobytes()+gyro.tobytes()).digest()
            signatures.setdefault(signature, set()).add(i)
            singles += int(len(t) == 1)
            count += 1
        previous = buffers11.ROOT
        try:
            buffers11.ROOT = store
            imu = buffers11.source(i, 'imu1')
            ranges[i] = (float(imu[0, -1]), float(imu[-1, -1]))
        finally:
            buffers11.ROOT = previous
    colliding = [(a, b) for a, b in PAIRS
                 if max(ranges[a][0], ranges[b][0]) <= min(ranges[a][1], ranges[b][1])]
    return dict(windows=count, single_packet=singles, min_gap_s=min_stride,
                duplicate_signatures_across_trips=sum(len(v)>1 for v in signatures.values()),
                overlapping_intervals=colliding,
                time_order=sorted(ranges, key=lambda j: ranges[j][0]))


def audit_labels(store):
    """Prove that each permutation preserves the label multiset per window."""
    changed = 0
    examined = 0
    for i in DEV:
        d = load_trip(store, i)
        ids = np.repeat(np.arange(len(d.sizes)), d.sizes)
        reference = d.truth[np.lexsort((d.truth, ids))]
        for j in range(1, TRIALS+1):
            y = labels(d, j)
            np.testing.assert_array_equal(reference, y[np.lexsort((y, ids))])
            changed += int((y[d.ev_indices] != d.truth[d.ev_indices]).sum())
            examined += len(d.ev_indices)
    return dict(changed=changed, examined=examined)


def interpolate(gt, query):
    """Interpolate the reference; do not extrapolate or bridge >200 ms gaps."""
    p = np.searchsorted(gt[:, -1], query)
    j = p.clip(1, len(gt)-1)
    delta = gt[j, -1] - gt[j-1, -1]
    fraction = (query-gt[j-1, -1])/delta
    interpolated = gt[j-1, :2] + fraction[..., None]*(gt[j, :2]-gt[j-1, :2])
    valid = (p > 0) & (p < len(gt)) & (delta <= .2)
    return interpolated, valid


def timed_windows(store, trial):
    """Score already committed choices. Positive shift means the reference is later."""
    if trial['trial'] != 0:
        raise ValueError('Only original decisions may be evaluated for clock shifts.')
    selection = {(i, k): np.asarray(c) for i, k, *c in trial['choices']}
    observations = []
    offsets = np.array(OFFSETS)/1000.
    for i in DEV:
        manifest = f'docs/dm11-{i}.json'
        if json.loads((store / manifest).read_text()) != json.loads((ROOT / manifest).read_text()):
            raise ValueError('Cache manifest differs.')
        previous = buffers11.ROOT
        try:
            buffers11.ROOT = store
            origin = buffers11.source(i, 'imu1')[0, -1] + 2.
            gt = buffers11.source(i, 'ground_truth')
        finally:
            buffers11.ROOT = previous
        for ix, t, v, g, y, _ in read(i):
            c = selection.pop((i, ix))
            if len(c) != 3 or (c < 0).any() or (c >= len(t)).any():
                raise ValueError('Invalid archived decision.')
            if c[0] != np.linalg.norm(v[:, :2], axis=1).argmin():
                raise ValueError('Baseline packet changed.')
            q = (origin+5.*ix+t)[:, None] + offsets
            r, ok = interpolate(gt, q)
            err = np.linalg.norm(v[:, None, :2]-r, axis=-1)
            if not ok[:, OFFSETS.index(0)].all():
                raise ValueError('Missing zero-shift labels.')
            np.testing.assert_allclose(err[:, OFFSETS.index(0)], y, rtol=0, atol=1e-7)
            observations.append((i, err, ok.all(0), c))
    if selection or len(observations) != 629:
        raise ValueError('Missing DVL windows.')
    return observations


def timing(store, trial):
    data = timed_windows(store, trial)
    common = [z for z in data if z[2].all()]
    # Sensitivity only: reference time used solely for scoring after commitment.
    calibration = np.concatenate([a for i, a, _, _ in common if 6 <= i <= 9])
    calibration_mean = calibration.mean(axis=0)
    best = min(range(len(OFFSETS)), key=lambda j: (calibration_mean[j], abs(OFFSETS[j]), j))
    table = []
    for population, ids in (('01-11', DEV), ('06-09', (6,7,8,9)),
                            ('01-05+10-11', (1,2,3,4,5,10,11))):
        rows = [(a, c) for i, a, _, c in common if i in ids]
        for k, ms in enumerate(OFFSETS):
            scored = np.array([a[c, k] for a, c in rows])
            out = summary(scored)
            table.append(dict(group=population, reference_shift_ms=ms, **out))
    return dict(common=len(common), total=len(data),
                valid_by_offset={ms: int(sum(row[2][j] for row in data)) for j, ms in enumerate(OFFSETS)},
                fit_dvl_packets=len(calibration),
                fit_mean={ms: float(v) for ms, v in zip(OFFSETS, calibration_mean)},
                fit_best_ms=OFFSETS[best], table=table)


def validate_trial(r, index, original):
    if r['trial'] != index or r['environment'] != original['environment']:
        raise ValueError('Wrong trial or mixed environments.')
    if r['counts'] != original['counts'] or sorted(map(int, r['folds'])) != list(DEV):
        raise ValueError('Data or folds changed.')
    for kind in ('shuffled', 'actual'):
        total = r[kind]
        parts = [row[kind] for row in r['folds'].values()]
        if total['n'] != 629:
            raise ValueError('Unexpected total.')
        for k in ('n', 'wins', 'losses'):
            if total[k] != sum(a[k] for a in parts):
                raise ValueError('Inconsistent counts.')
        for k in ('slow', 'nested', 'rank'):
            np.testing.assert_allclose(total[k], sum(a[k]*a['n'] for a in parts)/629, rtol=1e-10)
        for k in ('nested', 'rank'):
            np.testing.assert_allclose(total[k+'_gain'], 100*(1-total[k]/total['slow']), rtol=0, atol=1e-10)
    for i, row in r['folds'].items():
        if row['selected'] not in METHODS or row['actual']['n'] != r['counts'][i]['test']:
            raise ValueError('Unknown gate or incomplete trip.')
        if row['shuffled']['wins']+row['shuffled']['losses'] > row['changed']:
            raise ValueError('More wins and losses than different packet choices.')
    if r['actual']['slow'] != original['actual']['slow']:
        raise ValueError('Fixed policy changed.')


def permutation_score(real, null):
    values = np.asarray(null)
    if values.shape != (TRIALS,) or not np.isfinite(values).all() or not np.isfinite(real):
        raise ValueError('Incomplete set of permutations.')
    k = int(sum(values >= real))
    return dict(real=real, n=len(values), at_least_real=k,
                plus_one_tail=(k+1)/(len(values)+1), lo=float(values.min()),
                median=float(np.median(values)), hi=float(values.max()),
                q95=float(np.quantile(values, .95)))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_from_trials(all_trials):
    if len(all_trials) != TRIALS+1:
        raise ValueError('Missing permutations.')
    base = all_trials[0]
    table, by_trip = [], []
    for j, trial in enumerate(all_trials):
        validate_trial(trial, j, base)
        selected = Counter(row['selected'] for row in trial['folds'].values())
        table.append(dict(trial=j, **trial['shuffled'],
                          changes=sum(row['changed'] for row in trial['folds'].values()),
                          actual_nested_gain=trial['actual']['nested_gain'],
                          actual_rank_gain=trial['actual']['rank_gain'],
                          **{'n_'+k: selected[k] for k in METHODS}))
        for i, row in trial['folds'].items():
            by_trip.append(dict(trial=j, trip=int(i), selected=row['selected'],
                                **row['shuffled'], changes=row['changed'],
                                actual_nested_gain=row['actual']['nested_gain'],
                                actual_rank_gain=row['actual']['rank_gain']))
    return table, by_trip


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def make_report(store, results, out):
    trials = [json.loads((results / f'trial-{j:02d}.json').read_text())
              for j in range(TRIALS+1)]
    table, by_trip = rows_from_trials(trials)
    t = timing(store, trials[0])
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out/'permutations.csv', table)
    write_csv(out/'voyages.csv', by_trip)
    write_csv(out/'clock.csv', t.pop('table'))
    base = trials[0]
    previous = json.loads((PREVIOUS / 'doppler.json').read_text())['oof']['methods']
    score = {key: permutation_score(table[0][key], [a[key] for a in table[1:]])
             for key in ('nested_gain', 'rank_gain', 'actual_nested_gain', 'actual_rank_gain')}
    how_many = len(PAIRS)+len(DEV)
    record = dict(environment=base['environment'], revision=REV, seeds=SEEDS, gates=GATES,
                  trials=len(trials), trainings=len(trials)*len(SEEDS)*how_many,
                  per_trip=base['counts'], verified=base['verified'], score=score,
                  timing=t, leakage=leakage_check(store), labels=audit_labels(store),
                  fits=[dict(held=h, train=fit_ids(h))
                                  for h in PAIRS+tuple((i,) for i in DEV)],
                  old_means={k: previous[k]['mean'] for k in ('slow','first','neural','lever','linear','robust')},
                  inputs={str(p.relative_to(ROOT)): digest(p) for p in [
                      *(ROOT/f'docs/dm11-{i}.json' for i in DEV),
                      *(ROOT/f'data/packets11-{i}.npz' for i in DEV),
                      *[PREVIOUS/f for f in ('doppler.json', 'doppler.csv', 'inner.npz')],
                      *[ROOT/'training'/n for n in ('doppler16.py','doppler16_report.py',
                        'ranking13.py', 'nested13.py', 'doppler13.py', 'buffers11.py','score11.py')],
                      ROOT/'src/quality11.py', REPORT/'plan.md']})
    (out/'summary.json').write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    print(json.dumps(score, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, default=ROOT)
    parser.add_argument('--results', type=Path, default=ROOT/'run/doppler16')
    parser.add_argument('--out', type=Path, default=ROOT/'run/doppler16-report')
    opts = parser.parse_args()
    make_report(opts.store, opts.results, opts.out)
