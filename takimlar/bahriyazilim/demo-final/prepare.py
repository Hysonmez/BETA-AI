"""Produce an offline demonstration of the frozen V2.1 cautious policy.

The separate, continuously evaluated forecast is for display only. Neither
the future measurements nor the reference decisions enter the planner.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from training.clock21 import inputs
from src.upgrade21 import Delivery
from training.check21 import verify


def sources():
    longest = None
    for stream in inputs(True):
        if stream[0].startswith("DMIAN-"):
            yield stream
        elif longest is None or len(stream[2]) > len(longest[2]):
            longest = stream
    yield longest


def track(source, reference):
    key, starts, ts, x = source
    prior = key.startswith("DMIAN-")
    name, begin = (key, 0) if prior else key.rsplit("-", 1)
    label = ("H2OmniX · " + key[-2:]) if prior else "DIMDA · 01"
    ts = ts - ts[0]
    app = Delivery(cautious=True, clock_ns=lambda: now)
    frames = []
    requests = []
    baseline = []
    selected = None
    # Device timestamps drive this logical clock. Not a timing benchmark.
    for j, stamp in enumerate(ts[9::10]):
        now = int(stamp)
        block = x[j * 10:j * 10 + 10]
        means = block.astype("d").mean(0).round(5).tolist()
        rms = float(np.sqrt(np.square(block[:, :3].astype("d")).sum(1).mean()))
        r = app.push_imu(j, now, block, j in starts)
        if r['state'] in ('reset', 'aborted') or r.get('incoming') == 'busy':
            raise ValueError((key, j, r))
        if j in starts:
            if r.get('incoming') != 'accepted':
                raise ValueError('missing request')
            selected = j
            baseline.append(None)
        if selected is not None and selected <= j <= selected + 8:
            if baseline[-1] is None and rms <= 1.5:
                baseline[-1] = j
        if r['state'] == 'selected':
            yes = r['decision'] == 'oner'
            if yes and not app.take(r):
                raise ValueError('offer not accepted')
            assert r['request_seq'] == selected
            m, h = app.team.snapshot
            requests.append(dict(start=selected, pick=j, yes=yes,
                                 mu=round(float(r['estimate']), 6),
                                 high=round(float(r['upper']), 6),
                                 closed=int(r['closed_requests']),
                                 mild=m.n, rough=h.n))
        # The existing combined detector is stateless and sees only the
        # current and 19 previous complete blocks, even between requests.
        raw = None
        if j >= 19:
            value = app.team.tap.detector.infer(x[(j - 19) * 10:(j + 1) * 10])
            raw = round(float(value['estimate']), 5)
        frames.append([round(now / 1e9, 7), *means[:3], round(rms, 6), None, means[3:], raw])
    if len(requests) != len(starts):
        raise ValueError('incomplete trace')
    counts = [0] * 4
    for q, b in zip(requests, baseline):
        j = q['pick']
        first = q['start'] + 2
        ix = q['start'] if prior else int(begin) + (q['start'] - 19) * 10
        gold = reference[name, ix]
        t0 = ts[first * 10 + 9]

        def valid(target):
            samples = x[(target + 2) * 10:(target + 3) * 10, :3].astype("d")
            speed = np.sqrt(np.square(samples).sum(1).mean())
            delay = (ts[(target + 2) * 10 + 9] - t0) / 1e9
            return bool(speed <= 1.5 and delay <= .9000001)

        q.update(base=b, aiOK=valid(j), baseOK=valid(b) if b is not None else None)
        if (int(gold['slot']) != j - q['start'] or int(gold['yes']) != q['yes'] or
            int(gold['ok']) != q['aiOK'] or int(gold['closed']) != q['closed'] or
            int(gold['n_mild']) != q['mild'] or int(gold['n_rough']) != q['rough'] or
            abs(float(gold['truth']) - frames[j + 2][4]) > 3e-5 or
            abs(float(gold['mean']) - q['mu']) > 3e-5):
            raise ValueError((key, j, q, gold))
        if q['yes']:
            counts[0 if q['aiOK'] else 1] += 1
        if b is not None:
            counts[2 if q['baseOK'] else 3] += 1
    print(key, len(requests), counts, [(q['start'], q['pick'], q['base'], q['aiOK']) for q in requests if q['yes']])
    return dict(key=key, name=label, rows=frames, requests=requests)


def produce():
    verify(ROOT / 'docs/v21/replay')
    with (ROOT / 'docs/v21/replay/cautious/requests.csv').open() as f:
        gold = {(r['key'], int(r['ix'])): r for r in csv.DictReader(f)}
    tracks = [track(s, gold) for s in sources()]
    archived = json.loads((ROOT / 'docs/v16/health/long16/summary.json').read_text())
    hardware = dict(cpu=archived['system_busy_pct'], temp=archived['peak_temperature_C'],
                    rss=archived['peak_rss_kb'] / 1024)
    return dict(tracks=tracks, archive=hardware)


if __name__ == '__main__':
    (HERE / 'trace.json').write_text(json.dumps(produce(), allow_nan=False, separators=(',', ':')) + '\n')
