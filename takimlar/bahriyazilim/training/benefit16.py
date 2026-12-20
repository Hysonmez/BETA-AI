"""Does a frozen gyroscope-based trigger help the first subsequent DVL packet?

This is a forward-only replay of logged signals. DVL and reference data never
enter the two policies. The optional source pass commits all decisions before
loading DVL. Rows published for offline checking contain relative times only.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.task import ROOT
from src.predict09 import Candidate
from src.mission10 import Planner as GRU
from src.stop16 import Planner as Stop
from . import buffers11
from .external10 import blocks

DOC = ROOT / 'docs/v16/benefit'
GROUPS = {'prior': (1, 2, 3, 4, 5), 'seen': (12, 13)}
TRIPS = GROUPS['prior'] + GROUPS['seen']
MODELS = ('gru', 'stop')
METHODS = ('first', 'gru', 'stop', 'fixed4', 'rms')
CLOCK_MS = (-100, -50, 0, 50, 100)
ZERO = CLOCK_MS.index(0)
MAX_GAP = .30
DEADLINE = .9000001
PIN14 = 'e855a557f9c0e5bf293ff256e329b49e467368ebef183afb159d4c1e628e1fbf'
SEED = 16042
COUNT = 5000


def require(ok, why):
    if not ok:
        raise ValueError(why)


def group(i):
    for tag, trips in GROUPS.items():
        if i in trips:
            return tag
    raise ValueError('Unexpected trip')


def check_lock():
    """Check the independent V1.4 input list and the primary V1.6 model lock."""
    pin14 = DOC/'v14.sha256'
    require(hashlib.sha256(pin14.read_bytes()).hexdigest() == PIN14, 'V1.4 lock manifest changed')
    file = ROOT/'docs/v16/locked.sha256'
    for manifest in (pin14, file):
        for item in manifest.read_text().splitlines():
            sha, name = item.split('  ', 1)
            path = (ROOT/name).resolve()
            require(path.is_relative_to(ROOT.resolve()), 'bad pin path')
            require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, 'pin changed: '+name)
    return hashlib.sha256(file.read_bytes()).hexdigest()


def raw(store, i, name):
    group(i)
    manifest = f'docs/dm11-{i}.json'
    require(json.loads((store/manifest).read_text()) == json.loads((ROOT/manifest).read_text()),
            'unexpected source revision')
    original = buffers11.ROOT
    try:
        buffers11.ROOT = store
        # Reader validates the raw hash, shape, finite entries and time ordering.
        return buffers11.source(i, name)
    finally:
        buffers11.ROOT = original


def load_motion(i):
    group(i)
    with np.load(ROOT/f'data/motion11-{i}.npz', allow_pickle=False) as z:
        ix, g, rms = z['ix'], z['g'], z['speed']
    require(len(ix) > 0 and np.all(np.diff(ix) == 50), 'expected complete five-second series')
    require(g.shape == (len(ix), 29, 3) and rms.shape == (len(ix), 10), 'bad motion data')
    return ix, g, rms


def load_saved(i, label, mode):
    key = f'{label}.{group(i)}.DMIAN-{i:02d}'
    path = {'cpu': ROOT/'docs/v16/choices.npz', 'board': ROOT/'docs/v16/board/trace.npz'}[mode]
    with np.load(path, allow_pickle=False) as p:
        return p[key][:, :3]


def live_replay(app, ix, end, g, rms):
    """Feed the existing real-time state machine each completed block once."""
    app.reset()
    out = []
    requests = set(map(int, ix))
    for j in range(int(ix[-1])+12):
        event = app.push(float(end[j]-end[0]), g[j], float(rms[j]), request=j in requests)
        if event.get('fallback') or event['state'] in ('reset', 'busy', 'warming'):
            raise ValueError('reset, missing input or fallback in raw stream')
        if event['state'] == 'selected':
            k = event['slot']
            require(k >= 0 and j-k in requests, 'not a causal commitment')
            out.append([j-k, k, int(event['decision'] == 'oner')])
    require(len(out) == len(ix), 'incomplete selections')
    return np.asarray(out, dtype=int)


def replay(app, ix, g, rms):
    """Small packaged replay, without network or raw data, including delayed feedback."""
    app.reset()
    out = []
    for row, origin in enumerate(ix):
        for step in range(app.profile.cap+1):
            event = app.evaluate(g[row, step:step+20], step)
            require(not event.get('fallback'), 'fallback')
            if event['state'] == 'selected':
                break
        require(event['state'] == 'selected', 'uncommitted')
        out.append([origin, step, int(event['decision'] == 'oner')])
        # Non-overlapping requests. The chosen target is fully observed before
        # the next request. No other label from this request enters calibration.
        app.cal.observe(event['estimate'], float(rms[row, step]))
    return np.asarray(out, dtype=int)


def fixed_decisions(i, full=None):
    ix, g, rms = load_motion(i)
    decisions = {}
    for name, app in zip(MODELS, (GRU(Candidate()), Stop())):
        compact = replay(app, ix, g, rms)
        np.testing.assert_array_equal(compact, load_saved(i, name, 'cpu'))
        np.testing.assert_array_equal(compact, load_saved(i, name, 'board'))
        if full is not None:
            streamed = live_replay(app, ix, *full)
            np.testing.assert_array_equal(compact, streamed)
        decisions[name] = compact
    return decisions


def first_after(timestamps, threshold):
    """Strictly later packet. Never look backward and never replace an invalid packet."""
    indices = np.searchsorted(timestamps, threshold, side='right')
    return np.where(indices < len(timestamps), indices, -1)


def reference_error(gt, packet_time, velocity):
    """Error at the packet's own timestamp; no reference used to select the packet."""
    j = np.searchsorted(gt[:, -1], packet_time)
    k = j.clip(1, len(gt)-1)
    interval = gt[k, -1] - gt[k-1, -1]
    valid = (j > 0) & (j < len(gt)) & (interval <= .2)
    fraction = (packet_time-gt[k-1, -1])/interval
    estimate = gt[k-1, :2] + fraction[..., None]*(gt[k, :2]-gt[k-1, :2])
    return np.where(valid, np.linalg.norm(velocity-estimate, axis=-1), -1.)


def at_packet(imu, when):
    """RMS from the last ten IMU samples available at each packet."""
    k = np.searchsorted(imu[:, -1], when, side='right')-1
    idx = np.maximum(0, k[..., None] + np.arange(-9, 1))
    rms = np.rad2deg(np.sqrt(np.mean(np.sum(imu[idx, 3:6]**2, axis=-1), axis=-1)))
    ok = (k >= 9) & (when-imu[k, -1] <= .06) & (when-imu[idx[..., 0], -1] <= .18)
    return np.where(ok, rms, -1.)


def extract(store, i):
    imu = raw(store, i, 'imu1')
    end, _, g, rms = blocks(imu)
    ix, old_g, old_rms = load_motion(i)
    np.testing.assert_array_equal(g[ix[:, None]+np.arange(-19,10)], old_g)
    np.testing.assert_array_equal(rms[ix[:, None]+np.arange(2,12)], old_rms)
    decisions = fixed_decisions(i, (end, g, rms))
    # Only now expose the logged DVL timestamps and the reference to scoring.
    dvl = raw(store, i, 'dvl')
    gt = raw(store, i, 'ground_truth')
    # Column j is the j-th decision time. Preparation is complete at j+1,
    # and the target block is over at j+2. Only relative times are retained.
    origin = end[ix, None]
    ends = end[ix[:, None]+np.arange(12)]
    trigger = ends[:, 1:11]
    pos = first_after(dvl[:, -1], trigger)
    valid = pos >= 0
    packet = dvl[np.maximum(0, pos)]
    when = packet[..., -1]
    require(np.all(when[valid] > trigger[valid]), 'non-forward match')
    has_prev = valid & (pos > 0)
    require(np.all(dvl[pos[has_prev]-1, -1] <= trigger[has_prev]), 'skipped DVL packet')
    errors = np.stack([reference_error(gt, when + ms/1000., packet[..., :2])
                       for ms in CLOCK_MS], axis=-1)
    # -1 is a sentinel, never scored as a value.
    return dict(ends=ends-origin, packet=np.where(valid, when-origin, -1.),
                error=np.where(valid[...,None], errors, -1.),
                packet_rms=np.where(valid, at_packet(imu, when), -1.),
                observed_rms=rms[ix[:, None]+np.arange(10)],
                **{name: d[:,1:] for name, d in decisions.items()})


def prepare(store, path):
    lock = check_lock()
    packed = {}
    for i in TRIPS:
        for name, value in extract(store, i).items():
            packed[f'{i}.{name}'] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, lock=lock, offsets=CLOCK_MS, **packed)


def controls(observed):
    """At each newly observed block, choose the first low RMS or stop at step 8."""
    n = len(observed)
    # Last column always True. Block 8 is reserved if none of 0..7 passed.
    first = np.argmax(np.column_stack([observed[:, :8] <= 1.5, np.ones(n, bool)]), axis=1)
    return dict(first=np.zeros(n, int), fixed4=np.full(n,4,int), rms=first)


def read_matrix(path):
    lock = check_lock()
    batches = []
    with np.load(path, allow_pickle=False) as p:
        require(p['lock'].item() == lock, 'V1.6 lock mismatch')
        np.testing.assert_array_equal(p['offsets'], CLOCK_MS)
        for i in TRIPS:
            entries = {k: p[f'{i}.{k}'] for k in
                       ('ends','packet','error','packet_rms','observed_rms',*MODELS)}
            ix, g, rms = load_motion(i)
            n = len(ix)
            require(entries['ends'].shape == (n,12) and entries['error'].shape == (n,10,len(CLOCK_MS))
                    and entries['packet'].shape == (n,10), 'shape mismatch')
            require(all(np.isfinite(v).all() for v in entries.values()),'non-finite')
            trigger = entries['ends'][:, 1:11]
            arrive = entries['packet']
            valid = arrive >= 0.
            require(np.all(arrive[valid] > trigger[valid]), 'early DVL packet')
            require(np.all(np.diff(entries['ends'], axis=1) > 0.),'unordered IMU')
            require(np.all(entries['ends'][:,0] == 0.),'timings must be relative')
            require(np.all(entries['error'][~valid] == -1.), 'unexpected label')
            np.testing.assert_array_equal(entries['observed_rms'][:, 2:], rms[:, :8])
            decisions = fixed_decisions(i)
            for method in MODELS:
                np.testing.assert_array_equal(entries[method], decisions[method][:,1:])
            entries.update(rms=rms, trip=np.full(n, i), row=np.arange(1, n+1))
            batches.append(entries)
    return {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--store', type=Path, default=ROOT, help='Root containing run/dmian and docs/dm11-*.json')
    cli.add_argument('--out', type=Path, default=ROOT/'run/benefit16/forward.npz')
    opts = cli.parse_args()
    prepare(opts.store, opts.out)
    data = read_matrix(opts.out)
    print('Forward IMU replay matched archived choices on local and O1 CPU:', len(data['trip']))
