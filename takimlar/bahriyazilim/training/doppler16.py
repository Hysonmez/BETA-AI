"""DVL archive diagnostic. Never used by the real-time recommendation path.

One permutation per (trial, trip, window), shared by all training/validation folds.
Only development trips 1..11 are permitted. Board weights remain untouched.
"""
import argparse
import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from src.quality11 import ROOT, features, transform
from . import buffers11
from .doppler13 import GATES, predict
from .nested13 import select
from .ranking13 import DEV, SEEDS, train
from .score11 import read

REPORT = ROOT / 'docs/v16/doppler'
PREVIOUS = ROOT / 'docs/denetim13'
METHODS = ('slow',) + tuple(f'gate{v:g}' for v in GATES)
TRIALS = 20
PAIRS = tuple(combinations(DEV, 2))
OFFSETS = (-200, -100, -50, -25, 0, 25, 50, 100, 200)


@dataclass
class Trip:
    index: int
    # Training windows and packed labels in chronological order.
    x: np.ndarray
    sizes: np.ndarray
    truth: np.ndarray
    train_indices: np.ndarray
    # Completed 5-second subset, including windows of size one.
    evaluation: np.ndarray
    ev_sizes: np.ndarray
    ev_indices: np.ndarray
    slow: np.ndarray
    keys: list


def original_windows(store, i):
    """Read a local, trusted cache. No fetching or writing raw arrays."""
    if i not in DEV:
        raise ValueError('Only 01–11 are eligible.')
    store = Path(store)
    manifest = f'docs/dm11-{i}.json'
    pin = json.loads((ROOT / manifest).read_text())
    if json.loads((store / manifest).read_text()) != pin:
        raise ValueError('Source manifest does not match the pinned revision.')
    # The original reader verifies the raw SHA-256 hashes against this manifest.
    # Each process loads one cache synchronously before it starts model training.
    previous = buffers11.ROOT
    try:
        buffers11.ROOT = store
        rows = dict(buffers11.windows(i, 1.))
    finally:
        buffers11.ROOT = previous
    return rows


def load_trip(store, i):
    source = original_windows(store, i)
    held = {5*j: (t, v, g, y) for j, t, v, g, y, _ in read(i)}
    if set(held) != {k for k, row in source.items() if k % 5 == 0 and row is not None}:
        raise ValueError('Mismatched raw and packaged windows.')
    train_x, lengths, all_labels, fit, ev, ev_lengths, test, slow, keys = ([] for _ in range(9))
    total = tested = 0
    for k, row in source.items():
        if row is None:
            continue
        t, v, g, y = row
        if k in held:
            for original, packaged in zip(row, held[k]):
                np.testing.assert_array_equal(original, packaged)
        if (y < 0).any():
            continue
        if (t[0] < 0 or t[-1] > .9000001 or np.any(np.diff(t) <= 0)
                or not np.isfinite(y).all()):
            raise ValueError('Invalid timing or target.')
        f = features(v, g)
        n = len(y)
        positions = total + np.arange(n)
        if n >= 2:
            train_x.append(f)
            fit.append(positions)
        if k in held:
            ev.append(f)
            ev_lengths.append(n)
            test.append(positions)
            slow.append(tested + int(np.linalg.norm(v[:, :2], axis=1).argmin()))
            keys.append(k//5)
            tested += n
        lengths.append(n)
        all_labels.append(y)
        total += n
    return Trip(i, np.concatenate(train_x), np.asarray(lengths), np.concatenate(all_labels),
                np.concatenate(fit), np.concatenate(ev), np.asarray(ev_lengths),
                np.concatenate(test), np.asarray(slow), keys)


def labels(trip, trial):
    """Shuffle target values only. The five-second subset indexes this same vector."""
    if not 0 <= trial <= TRIALS or trip.index not in DEV:
        raise ValueError('Invalid trial or trip.')
    y = trip.truth.copy()
    if trial:
        rng = np.random.default_rng([1601, trial, trip.index])
        at = 0
        for n in trip.sizes:
            rng.shuffle(y[at:at+n])
            at += n
        if at != len(y):
            raise ValueError('Invalid segmentation.')
    return y


def fit_ids(hold):
    if len(hold) not in (1, 2) or len(set(hold)) != len(hold) or not set(hold) <= set(DEV):
        raise ValueError('Bad held-out fold.')
    return tuple(i for i in DEV if i not in hold)


def inner_for(held, results):
    """Use only the validation side of each pair, never the outer held trip."""
    if held not in DEV:
        raise ValueError('Invalid outer trip.')
    return [results[pair][pair[1-pair.index(held)]] for pair in PAIRS if held in pair]


def fit(trips, targets, hold):
    ids = fit_ids(hold)
    x = np.concatenate([trips[i].x for i in ids])
    y = np.concatenate([targets[i][trips[i].train_indices] for i in ids])
    n = np.concatenate([d.sizes[d.sizes >= 2] for d in map(trips.get, ids)])
    if len(x) != len(y) or len(x) != n.sum():
        raise ValueError('Training shape mismatch.')
    scale = np.maximum(.0001, np.sqrt(np.mean(x**2, axis=0)))
    z = transform(x, scale)
    params = [train(z, y, n, seed) for seed in SEEDS]
    return dict(scale=scale, train=ids,
                **{'rank'+str(k): np.stack(ws) for k, ws in enumerate(zip(*params))})


def decisions(pack, trip):
    if trip.index in pack['train']:
        raise ValueError('Training trip reused for scoring.')
    score = predict(pack, transform(trip.evaluation, pack['scale']), 'rank').mean(0)
    starts = trip.ev_sizes.cumsum()-trip.ev_sizes
    best = np.array([j + np.argmin(score[j:j+n]) for j, n in zip(starts, trip.ev_sizes)])
    gap = score[trip.slow] - score[best]
    gates = np.where(gap[:, None] > np.asarray(GATES), best[:, None], trip.slow[:, None])
    return np.column_stack((trip.slow, gates, best))


def normalized_gain(errors):
    means = errors.mean(0)
    if not np.isfinite(means).all() or means[0] <= 0:
        raise ValueError('Bad reference means.')
    return 100*(1-means[1:]/means[0])


def summary(err):
    gain = normalized_gain(err)
    return dict(n=len(err), slow=float(err[:, 0].mean()), nested=float(err[:, 1].mean()),
                rank=float(err[:, 2].mean()), nested_gain=float(gain[0]),
                rank_gain=float(gain[1]), wins=int(sum(err[:, 1] < err[:, 0])),
                losses=int(sum(err[:, 1] > err[:, 0])))


def trial_run(trips, trial):
    targets = {i: labels(d, trial) for i, d in trips.items()}
    validation = {}
    for hold in PAIRS:
        pack = fit(trips, targets, hold)
        validation[hold] = {}
        for i in hold:
            chosen = decisions(pack, trips[i])
            error = targets[i][trips[i].ev_indices][chosen]
            validation[hold][i] = normalized_gain(error[:, :-1])
    if trial == 0:
        # Reproduce all 55 × 2 × 5 original validation scores, not only the winners.
        with np.load(PREVIOUS / 'inner.npz', allow_pickle=False) as old:
            np.testing.assert_array_equal(old['pairs'], PAIRS)
            np.testing.assert_array_equal(old['seeds'], SEEDS)
            np.testing.assert_array_equal(old['gates'], GATES)
            observed = np.asarray([[validation[h][i] for i in h] for h in PAIRS])
            np.testing.assert_allclose(observed, old['inner'], rtol=0, atol=1e-10)
    outer, untouched, choices, folds = [], [], [], {}
    for i in DEV:
        d = trips[i]
        name = select(inner_for(i, validation))
        pack = fit(trips, targets, (i,))
        idx = decisions(pack, d)[:, [0, METHODS.index(name), -1]]
        y = targets[i][d.ev_indices][idx]
        actual = d.truth[d.ev_indices][idx]
        outer.append(y)
        untouched.append(actual)
        folds[i] = dict(selected=name, shuffled=summary(y), actual=summary(actual),
                        changed=int(sum(idx[:, 1] != idx[:, 0])))
        if trial == 0:
            starts = d.ev_sizes.cumsum()-d.ev_sizes
            choices.extend([[i, key, *map(int, row-start)]
                            for key, row, start in zip(d.keys, idx, starts)])
    result = dict(trial=trial, shuffled=summary(np.concatenate(outer)),
                  actual=summary(np.concatenate(untouched)), folds=folds)
    if trial == 0:
        prev = json.loads((PREVIOUS / 'doppler.json').read_text())['nested']
        if {str(i): v['selected'] for i, v in folds.items()} != prev['chosen']:
            raise ValueError('Threshold selection changed.')
        old = prev['total']['methods']['nested']
        np.testing.assert_allclose(result['actual']['nested_gain'], old['gain'], rtol=0, atol=1e-10)
        with (PREVIOUS / 'doppler.csv').open() as f:
            original = [[int(r[k]) for k in ('trip','request','slow','nested','rank')]
                        for r in csv.DictReader(f) if r['split'] == 'oof']
        np.testing.assert_array_equal(choices, original)
        result['verified'] = dict(outer=11, windows=len(choices), inner_scores=int(observed.size))
        result['choices'] = choices
    return result


def run(store, out, ids):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    trips = {i: load_trip(store, i) for i in DEV}
    if sum(len(d.keys) for d in trips.values()) != 629:
        raise ValueError('Scoring windows changed.')
    out.mkdir(parents=True, exist_ok=True)
    for trial in ids:
        path = out / f'trial-{trial:02d}.json'
        if path.exists():
            raise FileExistsError(path)
        result = trial_run(trips, trial)
        result['environment'] = dict(python=sys.version.split()[0], torch=str(torch.__version__),
                                     numpy=np.__version__)
        result['counts'] = {i:dict(train=int((d.sizes >= 2).sum()), train_packets=len(d.x),
                                 test=len(d.keys), test_packets=len(d.evaluation))
                            for i,d in trips.items()}
        path.write_text(json.dumps(result, allow_nan=False, indent=2)+'\n')
        print(trial, result['shuffled'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, default=ROOT, help='Root holding run/dmian and docs/dm11-*.json.')
    parser.add_argument('--out', type=Path, default=ROOT/'run/doppler16')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=TRIALS)
    opts = parser.parse_args()
    if not 0 <= opts.start <= opts.end <= TRIALS:
        parser.error('trial range must be within 0..20')
    run(opts.store, opts.out, range(opts.start, opts.end+1))


if __name__ == '__main__':
    main()
