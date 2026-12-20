"""Cross-check the diagnostic replay against real single-block streaming API calls."""
import argparse
import json

import numpy as np

from .predictability16 import GRU, Candidate, Stop, OUT, checked_inputs, origins, replay


def streamed(app, d, ix):
    app.reset()
    request = set(ix)
    results = []
    for i, (clock, gyro, value) in enumerate(zip(d['end'], d['g'], d['speed'])):
        event = app.push(float(clock), gyro, float(value), request=(i in request))
        if event.get('fallback') or event['state'] not in ('idle', 'wait', 'selected'):
            raise ValueError('streaming failure')
        if event['state'] == 'selected':
            if i-event['slot'] != ix[len(results)]:
                raise ValueError('stream origin mismatch')
            results.append((event['slot'], event['decision'] == 'oner',
                            event['estimate'], event['upper']))
    if len(ix) != len(results) or app.pending is not None:
        raise ValueError('missing measurement')
    return np.array(results)


def check():
    series = checked_inputs(OUT)
    results = {}
    for name, app in [('gru', GRU(Candidate())), ('stop', Stop())]:
        n, max_diff = 0, 0.
        for phase in range(50):
            for d in series.values():
                ix, _ = origins(d['end'], phase)
                a = streamed(app, d, ix)
                b, _ = replay(app, d['speed'], d['g'], ix)
                np.testing.assert_array_equal(a[:, :2], b[:, :2])
                np.testing.assert_allclose(a[:, 2:], b[:, 2:], atol=1e-9, rtol=0)
                n += len(a)
                max_diff = max(max_diff, float(abs(a[:, 2:]-b[:, 2:]).max()))
        results[name] = dict(matched_slots_and_decisions=n, largest_difference_mu_or_upper=max_diff)
    return json.dumps(results, indent=2, allow_nan=False)+'\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    text = check()
    path = OUT/'streaming.json'
    if args.write:
        path.write_text(text)
    elif path.read_text() != text:
        raise ValueError('stream summary mismatch')
    print(text)
