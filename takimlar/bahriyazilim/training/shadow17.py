"""Exploratory delayed feedback. Each request starts before any outcome is accessible."""
import argparse
from collections import deque
from dataclasses import replace
import json
import numpy as np
from .replay17 import OLD, NEW, app, cases, baseline, DOC, verify

METHODS = ('v17', 'v16', 'v14cap8')


class Selector:
    def __init__(self):
        self.history = deque(maxlen=40)
        self.current = 0
        self.pending = False

    def start(self):
        if self.pending:
            raise RuntimeError('outcome still pending')
        self.pending = True
        if len(self.history) >= 10:
            losses = np.mean(self.history, axis=0)
            best = int(np.argmin(losses))
            if losses[self.current] - losses[best] >= .01:
                self.current = best
        return self.current

    def complete(self, actual, delay, offers):
        if not self.pending:
            raise RuntimeError('no pending request')
        x = np.asarray((actual, delay, offers), dtype='d')
        if x.shape != (3, 3) or not np.isfinite(x).all() or x.min() < 0 or not np.isin(x[2], [0,1]).all():
            raise ValueError('invalid observation')
        rms, wait, yes = x
        ok = (rms <= baseline.LIMIT) & (wait <= baseline.DEADLINE)
        self.history.append(np.log1p(rms) + yes * np.where(ok, -.05, .5) + .01*wait)
        self.pending = False


def stream(cube, pohang=False):
    if cube.ndim != 3 or cube.shape[1:] != (3, 10):
        raise ValueError('three matching decision traces expected')
    if not (cube[:, :, 0] == cube[:, 0:1, 0]).all() or not (cube[:, :, 5] == cube[:, 0:1, 5]).all():
        raise ValueError('unaligned requests')
    if np.any(np.diff(cube[:, 0, 0]) < 31) or np.any(cube[:, :, 1] > 8):
        raise ValueError('overlap or insufficient lead')
    choices = []
    for t, index in enumerate(cube[:, 0, 0]):
        if not t or (not pohang and index-cube[t-1, 0, 0] != 50):
            selector = Selector()
        choices.append(selector.start())
        past = cube[t]
        selector.complete(past[:, 6], past[:, 7], past[:, 2])
    return np.array(choices)


def evaluate():
    out = {}
    old = app('v14')
    old.profile = replace(old.profile, cap=8)
    lock = verify()
    if lock != json.loads((DOC/'board/metrics.json').read_text())['lock']:
        raise ValueError('wrong evidence')
    with np.load(DOC/'board/trace.npz', allow_pickle=False) as board:
        for group in OLD + NEW:
            selections, streams = [], []
            for key, ix, g, y, t in cases(group):
                capped = baseline.series(old, key, ix, g, y, t)
                cube = np.stack([board[f'{name}.{group}.{key}'] for name in METHODS[:2]]+[capped], axis=1)
                selections.append(stream(cube, key in baseline.POHANG))
                streams.append(cube)
            chosen = np.concatenate(selections)
            data = np.concatenate(streams)
            stats = {'policy_counts':dict(zip(METHODS, np.bincount(chosen,minlength=3).tolist()))}
            for i,name in enumerate((*METHODS,'shadow')):
                rows = data[:,i] if i<3 else data[np.arange(len(data)),chosen]
                info = baseline.describe(rows)
                stats[name] = {k:info[k] for k in ('n','gain','wait_ms','correct','wrong','late')}
            out[group] = stats
            print(group,stats['policy_counts'],round(stats['shadow']['gain'],3),
                  *(stats['shadow'][k] for k in ('correct','wrong','late')),flush=True)
    return out


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=type(DOC))
    dest=p.parse_args().out
    result=evaluate()
    if dest:
        dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    else:
        if json.loads((DOC/'shadow/summary.json').read_text())!=result:
            raise ValueError('shadow results changed')
