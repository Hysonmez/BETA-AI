"""Retrospective, label-free prefix filter for the locked 20/100 ms diagnostic.

No target labels enter the prefix or the filter. A rejected first candidate ends
that request. The later stream is not ranked and never updates the cutoffs.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from src.fast16 import fast_input, decode
from src.predict09 import session
from src.task import ROOT
from .fast16 import DOC, NEW

DEST = ROOT / 'docs/v16/rate'
LIMIT = 1.5
DEADLINE = .9000001
MODES = {'coarse': 100, 'fast': 20}
SCREENS = {'base': None, '25%': 4, '50%': 2}
CUT_HASH = '0075fcba1e93a6ebf59dd8d79b1220fbbbc8d4bb74bdc017d81e28cc72382fcc'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def first(n, predict):
    """Only query still undecided rows. Missing candidates have cost +inf."""
    slot = np.full(n, -1, dtype=int)
    upper = np.full(n, np.inf)
    for j in range(9):
        pending = np.flatnonzero(slot < 0)
        if pending.size == 0:
            break
        z = predict(pending, j)
        require(z.shape == (len(pending), 3) and np.isfinite(z).all(), 'prediction')
        ok = (z[:, 1] <= LIMIT) & (z[:, 2] >= .90)
        idx = pending[ok]
        slot[idx], upper[idx] = j, z[ok, 1]
    return slot, upper


def predict_first(g, models, coarse):
    require(g.shape == (len(g), 140, 3) and len(g) > 0, 'shape')
    def step(ix, j):
        # Only the two seconds ending at the current decision are visible here.
        x, s = fast_input(g[ix, 5*j:5*j+100], coarse)
        return np.mean([decode(m.run(None, {'x': x})[0], s) for m in models], axis=0)
    return first(len(g), step)


def threshold(history, divisor):
    """Quantile over *all* earlier requests. Refusals occupy the end of the list."""
    h = np.asarray(history, dtype=np.float64)
    require(h.ndim == 1 and divisor in (2, 4), 'bad prefix')
    require(np.all(((h >= 0) & (h <= LIMIT)) | np.isposinf(h)), 'bad upper')
    k = len(h) // divisor
    eligible = np.sort(h[np.isfinite(h)])
    if not k or not len(eligible):
        return -np.inf
    if len(eligible) < k:
        return LIMIT
    cut = eligible[k-1]
    if len(eligible) > k and eligible[k] == cut:
        return np.nextafter(cut, -np.inf)  # keep or discard a tie as a group
    return cut


def apply(candidate, cut):
    slot, upper = candidate
    require(np.isfinite(cut) and cut <= LIMIT or cut == -np.inf, 'unsafe cutoff')
    return np.where((slot >= 0) & (upper <= cut), slot, -1)


def validate_pair(past, later):
    require(past['key'] == later['key'] and past['key'] in NEW, 'different trips')
    require(past['start'] + past['size'] < later['offset'] and
            np.isfinite(later['gap_s']) and later['gap_s'] > 143, 'overlap or gap')
    require(past['cut'] == f"cut-{past['key']}.npz" and
            later['cut'] == f"cut-fast-{later['key']}.npz", 'cut order')


def streams():
    src = (DOC/'cuts.json').read_bytes()
    require(hashlib.sha256(src).hexdigest() == CUT_HASH, 'changed cuts')
    records = json.loads(src)
    for name in NEW:
        past, later = [r for r in records if r['key'] == name]
        validate_pair(past, later)
        for r in (past, later):
            digest = hashlib.sha256((DOC/r['cut']).read_bytes()).hexdigest()
            require(digest == r['cut_hash'], 'cut checksum')
        yield name, past, later


def models_for(mode):
    weights = {file: sha for sha, file in
               (line.split('  ', 1) for line in (DOC/'weights.sha256').read_text().splitlines())}
    models = []
    for seed in (1611, 1612):
        name = f'v16/{mode}-{seed}.onnx'
        require(hashlib.sha256((ROOT/'model'/name).read_bytes()).hexdigest()
                == weights['model/'+name], 'model checksum')
        models.append(session(name))
    return models


def counts(choice, y, t):
    """The 10th goal is included as an opportunity but never a selectable slot."""
    require(y.shape == t.shape == (len(choice), 10) and np.isfinite(y).all() and
            np.isfinite(t).all() and np.all(y >= 0) and np.all(t[:, 0] == 0) and
            np.all(np.diff(t) > 0) and np.all((choice >= -1) & (choice < 9)), 'bad labels')
    rows = np.flatnonzero(choice >= 0)
    col = choice[rows]
    wrong = y[rows, col] > LIMIT
    late = t[rows, col] > DEADLINE
    return dict(n=len(choice), issued=len(rows), wrong=int(wrong.sum()), late=int(late.sum()),
                correct=int((~(wrong | late)).sum()),
                opportunities=int(((y <= LIMIT) & (t <= DEADLINE)).any(axis=1).sum()))


def percent(a, n):
    return f'{100*a/n:.2f}' if n else ''


def summarize(keys, selected, target, trip, y, t):
    rows = []
    for mode, ms in MODES.items():
        r = counts(selected[mode], y, t)
        rows.append(dict(trip=trip, target=target, input_ms=ms, **r,
                         issued_pct=percent(r['issued'], r['n']),
                         wrong_pct=percent(r['wrong'], r['issued']),
                         recall_pct=percent(r['correct'], r['opportunities'])))
    if trip == 'total' and target == 'base':
        orig = json.loads((DOC/'results.json').read_text())
        for mode, row in zip(MODES, rows):
            ref = next(r for r in orig if r['mode'] == mode and r['group'] == 'extra')
            require(row['issued'] == ref['approved'] and
                    all(row[k] == ref[k] for k in ('n', 'wrong', 'late', 'correct', 'opportunities')),
                    'locked decisions changed')
    coarse, fast = selected['coarse'], selected['fast']
    a, b = coarse >= 0, fast >= 0
    keys.append(dict(trip=trip, target=target, n=len(a), both=int((a & b).sum()),
                     only_100=int((a & ~b).sum()), only_20=int((~a & b).sum()),
                     neither=int((~a & ~b).sum()), same_slot=int((a & (coarse == fast)).sum())))
    return rows


def run():
    nets = {name: models_for(name) for name in MODES}
    cuts, stats, overlaps = [], [], []
    pooled = {target: [] for target in SCREENS}
    for trip, past, later in streams():
        # Read only gyro from the past. Freeze all thresholds before loading later gyro.
        limits = {}
        with np.load(DOC/past['cut'], allow_pickle=False) as p:
            g = p['g']
            require(len(g) == past['n'], 'prefix length')
            for mode, ms in MODES.items():
                _, history = predict_first(g, nets[mode], mode == 'coarse')
                for target, divisor in SCREENS.items():
                    cut = threshold(history, divisor) if divisor else LIMIT
                    limits[mode, target] = cut
                    cuts.append(dict(trip=trip, target=target, input_ms=ms, prefix_n=len(g),
                                     eligible=int(np.isfinite(history).sum()),
                                     quota=len(g)//divisor if divisor else '',
                                     kept=int((history <= cut).sum()),
                                     upper_dps=f'{cut:.7f}' if np.isfinite(cut) else 'none',
                                     gap_s=later['gap_s']))
        with np.load(DOC/later['cut'], allow_pickle=False) as q:
            g = q['g']
            require(len(g) == later['n'], 'future length')
            cand = {m: predict_first(g, nets[m], m == 'coarse') for m in MODES}
            decisions = {target: {m: apply(cand[m], limits[m, target]) for m in MODES}
                         for target in SCREENS}
            y, t = q['y'], q['t']  # first use of labels, after every decision is fixed
        for target, selected in decisions.items():
            stats.extend(summarize(overlaps, selected, target, trip, y, t))
            pooled[target].append((selected, y, t))
    for target, rows in pooled.items():
        maps, ys, ts = zip(*rows)
        selected = {m: np.concatenate([d[m] for d in maps]) for m in MODES}
        stats.extend(summarize(overlaps, selected, target, 'total', np.concatenate(ys), np.concatenate(ts)))
    return {'thresholds.csv': cuts, 'results.csv': stats, 'overlap.csv': overlaps}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, help='Write CSVs here. By default verify the packaged tables.')
    out = p.parse_args().out
    tables = run()
    if out:
        out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        if out:
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
            (out/name).write_text(buf.getvalue())
        else:
            with (DEST/name).open() as f:
                ref = list(csv.DictReader(f))
            require(len(ref) == len(rows), name)
            for a, b in zip(ref, rows):
                require(a.keys() == b.keys(), name)
                for field, label in a.items():
                    if field == 'upper_dps' and label != 'none':
                        require(abs(float(label)-float(b[field])) < 1.e-5, name)
                    else:
                        require(label == str(b[field]), f'{name} {field}')
    print('forward_rate16 OK', ', '.join(f'{len(r)} {k}' for k, r in tables.items()))


if __name__ == '__main__':
    main()
