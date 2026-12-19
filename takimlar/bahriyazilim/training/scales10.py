"""Retrospective comparison on the first 1,686 requests only, keeping the GRU slots fixed."""
import json
import math

import numpy as np

from src.final08 import COUNTS, ROOT, load


def trial(rows, estimate, measured, scale):
    residuals, upper = [], []
    for i, row in enumerate(rows):
        if row['past'] == 0:
            residuals.clear()
        margin = 1.453507661819458 * (.04 + .16 * estimate[i])
        if len(residuals) >= 10:
            recent = sorted(residuals[-40:])
            rank = min(len(recent), math.ceil(.9 * (len(recent) + 1)))
            margin = max(margin, recent[rank - 1] * scale[i])
        upper.append(estimate[i] + margin)
        # The outcome becomes available only after making this decision.
        residuals.append((measured[i] - estimate[i]) / scale[i])
    accept = np.asarray(upper) <= 1.5
    good = measured <= 1.5
    return dict(correct=int(sum(accept & good)), wrong=int(sum(accept & ~good)),
                missed=int(sum(~accept & good)), coverage=float(np.mean(measured <= upper)))


def compare():
    rows = json.loads((ROOT / 'docs/card09/kararlar.json').read_text())['rows'][:1686]
    parts = []
    index = 0
    for key, n in COUNTS.items():
        ix, _, gyro, _ = load(ROOT / 'test-seti', key)
        if any(r['key'] != key or r['ix'] != j for r, j in zip(rows[index:index+n], ix)):
            raise ValueError('Order mismatch for ' + key)
        parts.append(gyro)
        index += n
    if len(rows) != index:
        raise ValueError('Incomplete 1686-task comparison')
    history = np.array([g[r['slot']:r['slot']+20] for g, r in zip(np.concatenate(parts), rows)])
    y = np.array([r['measured'] for r in rows])
    mu = np.array([r['estimate'] for r in rows])
    delta = np.sqrt(np.mean(np.sum(np.diff(history, axis=1)**2, axis=-1), axis=-1))
    rms = np.sqrt(np.mean((history * history).sum(-1), axis=-1))
    scales = {
        'fixed': np.ones(len(mu)), 'sqrt_forecast': np.sqrt(.25 + mu),
        'sqrt_rms': np.sqrt(.25 + rms), 'rms': .25 + rms,
        'sqrt_delta': np.sqrt(.1 + delta), 'delta': .1 + delta,
        'forecast_delta': .25 + mu + delta, 'forecast_rms': .25 + mu + rms,
    }
    return {k: trial(rows, mu, y, v) for k, v in scales.items()}


if __name__ == '__main__':
    print(json.dumps(compare(), indent=2))
