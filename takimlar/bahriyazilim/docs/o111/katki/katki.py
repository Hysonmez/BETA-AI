"""Locked STABIL GRU timing ablation. No training, hardware, or network access.

python3 -B katki.py --root PATH_TO_BAHRIYAZILIM --out NEW_DIR

Individual policies see only their own past and a single 20x3 gyro window per
decision. The scoring harness waits for all policies to commit before revealing
targets. The archived board trace is consulted only after the local replay.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
import onnxruntime

HERE = Path(__file__).resolve().parent
MODELS = ('frequency', 'linear', 'v08', 'tcn', 'gru')
METHODS = ('first', 'fixed3', 'previous', 'reverse19', 'observed') + MODELS
NAMES = dict(first='İlk fırsat', fixed3='Sabit 3 adım', previous='Önceki isteğin zamanı',
             reverse19='GRU, ilk 19 blok ters', observed='Anlık eşik',
             frequency='Frekans uyumu', linear='Doğrusal', v08='V0.8', tcn='TCN', gru='GRU')
REF = METHODS.index('gru')
REPS, BLOCK, SEED = 5000, 10, 31410
LIMIT, CAP = 1.5, 9
LOCKS = {
    'model/gru09.onnx': '4ae4be1151a82b3a1ec8c261de032fc9e793a789c7957e7bf64dfc150718da16',
    'model/choice09.json': '0f23692a463ae170e5272abad527305d65e69c914d741dd83136d72bca5850f5',
    'src/evaluate10.py': '83510b177d4c4079e0588deece70d603790a15dfc5828389399ada835ed34dfd',
    'src/predict09.py': 'cc6e5b05d670f33fb536a2b21683ca551f43fdbf81f6f923cc6aa37cfb522b36',
    'src/mission10.py': '04f2f43757b6f855b09f6d8389b2649afd979c24bbdb759c40b1243f51cb751a',
    'src/mission09.py': '1e4cd9c40d16ccc51020bd629b2815cc4ce2ffc3820a73ac486878b94259da7a',
    'docs/card10/fresh10.json': 'bff03580f0ef13a6c86b5cdc828eafefc79dd2d2b01c33d4fde7f81887bbe925',
    'docs/v16/board/trace.npz': '3b8a04f26253a7c12069860582c508c9fac078e73701e7c9bb3a7fc22e85cb4e',
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(root):
    paths = set(root / k for k in LOCKS)
    for pattern in ['data/blind10-*.npz', 'test-seti/**/*.npz', 'src/*.py']:
        paths.update(root.glob(pattern))
    for name in ['docs/baselines10.json', 'docs/select09.json', 'docs/sources10.json',
                 'model/task.npz', 'model/task.onnx', 'model/tcn09.onnx']:
        paths.add(root / name)
    hashes = {str(p.relative_to(root)): sha(p) for p in sorted(paths)}
    for path, expected in LOCKS.items():
        check(hashes[path] == expected, 'changed source ' + path)
    return hashes


def segments(root, ev):
    for key in ev.COUNTS:
        yield 'main', key, ev.load(root/'test-seti', key)
    for key in ev.UNSEEN:
        yield 'main', 'suffix-' + key, ev.segment(root/'test-seti', key)[:4]
    fresh = {p['key']: p for p in read(root/'docs/sources10.json') if 'error' not in p}
    for key in ev.UNSEEN:
        with np.load(root/'data'/('blind10-' + key + '.npz'), allow_pickle=False) as file:
            data = tuple(file[name] for name in ('ix', 't', 'g', 'speed'))
        n = fresh[key]['n']
        check(fresh[key]['gap'] >= 142, 'later interval')
        check(all(a.shape == shape and np.isfinite(a).all() for a, shape in zip(
            data, ((n,), (n, 29), (n, 29, 3), (n, 10)))), 'fresh data shape')
        check(np.all(np.diff(data[0]) >= 50) and np.all(abs(np.diff(data[1]) - .1) < .06)
              and np.all(data[3] >= 0), 'fresh data order or labels')
        yield 'fresh', key, data


class Contest:
    """State of a single segment. Selection has no timestamp or target input."""
    def __init__(self, root):
        from src.predict09 import Forecast, Candidate
        from src.mission10 import VesselMargin, motion_scale
        self.margin = {name: p['margin'] for name, p in read(root/'docs/select09.json')['models'].items()}
        self.margin['v08'] = 0.0
        self.forecast = Forecast(MODELS)
        self.gru = Candidate()
        self.calibration = VesselMargin
        self.motion_scale = motion_scale
        check(self.gru.cfg['weights'] == {'gru': 1.} and self.margin['gru'] == self.gru.cfg['margin'] == 0., 'GRU')
        for net in list(self.forecast.nets.values()) + list(self.gru.forecast.nets.values()):
            check(net.get_providers() == ['CPUExecutionProvider'], 'CPU only')
            net.disable_fallback()
        self.reset()

    def reset(self):
        self.previous = 3
        self.cal = {name: self.calibration(self.gru.cfg) for name in METHODS}

    def step(self, history, j, committed):
        # No later gyro windows, future labels or trial identity enter this function.
        check(history.shape == (20, 3), 'prefix')
        predictions, scales = self.forecast(history[None])
        s = float(scales[0, 0])
        last = float(np.linalg.norm(history[-1]))
        choose = dict(first=j == 0, fixed3=j == 3, previous=j == self.previous,
                      observed=j == CAP or last <= .75 * s)
        if 'reverse19' not in committed:
            # Reverse the older 19 blocks. Keep magnitude distribution and latest vector.
            rev = np.concatenate((history[-2::-1], history[-1:]))
            choose['reverse19'] = self.gru.choose(rev, j)[0]
        for method in MODELS:
            y = predictions[method][0]
            choose[method] = j == CAP or y[0] <= min(y[1:10-j]) + self.margin[method] * s
        # Shared frozen GRU confidence rule. Only timing changes between arms.
        mu = float(predictions['gru'][0, 0])
        for method, take in choose.items():
            if take and method not in committed:
                cal = self.cal[method]
                cal.pending_scale = self.motion_scale(history)
                committed[method] = j, mu, cal.upper(mu), last
        return len(committed) == len(METHODS)

    def decide(self, windows):
        committed = {}
        for j, history in enumerate(windows):
            if self.step(history, j, committed):
                break
        check(len(committed) == len(METHODS), 'deadline')
        self.previous = committed['gru'][0]
        return committed

    def observe(self, committed, labels, clocks):
        # Each arm learns only the outcome of its own selected slot for future requests.
        rows = []
        for method in METHODS:
            j, mu, upper, last = committed[method]
            value = float(labels[j])
            wait_ms = float(clocks[j + 19] - clocks[19]) * 1000
            self.cal[method].observe(mu, value)
            rows.append((j, value, wait_ms, mu, upper, last))
        return rows


J, VALUE, MS, MU, UPPER, LAST = range(6)


def replay(model, ev, group, key, data):
    ix, t, g, y = data
    model.reset()
    records = []
    for i, index in enumerate(ix):
        if i and key not in ev.POHANG and ix[i-1] + 50 != index:
            model.reset()
        # Allocate a separate buffer. Reading beyond this prefix is impossible.
        choices = model.decide(g[i, j:j+20].copy() for j in range(CAP + 1))
        records.append(model.observe(choices, y[i], t[i]))
    table = np.array(records, dtype=float)
    check(np.isfinite(table).all() and np.min(table) >= 0, 'nonfinite output')
    # Full original planner on the same requests, no changes to its decision logic.
    ref = ev.measure(model.gru, key, data)
    a = table[:, REF]
    for col, field in [(J, 'slot'), (VALUE, 'measured'), (MU, 'estimate'), (UPPER, 'upper')]:
        check(np.array_equal(a[:, col], [r[field] for r in ref]), 'original replay ' + key + ' ' + field)
    check(np.array_equal(a[:, UPPER] <= LIMIT, [r['decision'] == 'oner' for r in ref]), 'approval')
    check(np.all(a[:, MS] == np.array([r['delay'] for r in ref]) * 1000), 'timestamps')
    return dict(name=key, voyage=key.split('suffix-')[-1], ix=ix, table=table, group=group)


def verify_board(root, runs):
    delta = {}
    fresh = read(root/'docs/card10/fresh10.json')
    with np.load(root/'docs/v16/board/trace.npz', allow_pickle=False) as z:
        for r in runs:
            # V1.6 holdout is a different interval. V1.0 provides summaries for the 481.
            if r['group'] == 'fresh':
                summary = summarize(r['table'])['gru']
                original = fresh[r['name']]['v10']
                for col in ('n', 'better','same','worse'):
                    check(summary[col] == original[col], 'archived 481 ' + col)
                for col in ('good', 'wrong'):
                    check(summary['gru'][col] == original[col], 'archived 481 ' + col)
                check(abs(summary['gain_pct'] - original['gain']) < 1e-7 and
                      abs(summary['mean_wait_ms'] - 1000*original['wait']) < 1e-6, 'archived 481 timing')
                continue
            key = 'gru.legacy.' + r['name']
            archived = z[key]
            x = r['table'][:, REF]
            check(np.array_equal(r['ix'], archived[:, 0]) and np.array_equal(x[:, J], archived[:, 1])
                  and np.array_equal(x[:, UPPER] <= LIMIT, archived[:, 2]), 'O1 decision ' + key)
            for name, v, board in [('first', r['table'][:, 0, VALUE], 5), ('value', x[:, VALUE], 6),
                                   ('delay_s', x[:, MS]/1000, 7), ('estimate', x[:, MU], 3), ('upper', x[:, UPPER], 4)]:
                d = np.max(np.abs(v - archived[:, board]))
                delta[name] = float(max(delta.get(name, 0.), d))
                check(np.allclose(v, archived[:, board], rtol=2e-5, atol=2e-6), name + ' O1 ' + key)
    return delta


def verify_previous(root, runs):
    previous = read(root / 'docs/baselines10.json')
    diffs = []
    for group, parts in [('later', [r for r in runs if r['name'].startswith('suffix-')]),
                         ('fresh', [r for r in runs if r['group'] == 'fresh'])]:
        table = np.concatenate([r['table'] for r in parts])
        for name, row in previous[group].items():
            x = table[:, METHODS.index(name)]
            gain = 100*(1 - x[:, VALUE].mean() / table[:, 0, VALUE].mean())
            diffs.append(abs(gain - row['gain']))
            check(abs(gain - row['gain']) < 1e-6 and abs(x[:, MS].mean() - row['ms']) < 1e-4
                  and int((x[:, VALUE] <= LIMIT).sum()) == row['suitable'], 'prior baseline ' + name)
    return float(max(diffs))


def summarize(table):
    first = table[:, 0, VALUE]
    results = {}
    for m, name in enumerate(METHODS):
        x = table[:, m]
        v = x[:, VALUE]
        yes = x[:, UPPER] <= LIMIT
        calm = v <= LIMIT
        late = x[:, MS] > 900.0001
        stats = dict(n=len(x), gain_pct=float(100*(1 - v.mean()/first.mean())), mean_rms=float(v.mean()),
                     mean_wait_ms=float(x[:, MS].mean()), p95_wait_ms=float(np.percentile(x[:, MS], 95)),
                     late=int(late.sum()), calm=int(calm.sum()), better=int((v < first).sum()),
                     same=int((v == first).sum()), worse=int((v > first).sum()))
        for gate, approved in [('gru', yes), ('last', x[:, LAST] <= LIMIT)]:
            wrong = int((approved & ~calm).sum())
            stats[gate] = dict(yes=int(approved.sum()), good=int((approved & calm).sum()), wrong=wrong,
                               wrong_pct=100*wrong/int(approved.sum()) if approved.any() else None,
                               on_time_good=int((approved & calm & ~late).sum()), late=int((approved & late).sum()))
        results[name] = stats
    return results


def paired_intervals(parts):
    """Paired circular block resampling within each segment, fixed segment size."""
    pooled = np.concatenate([r['table'] for r in parts])
    v = pooled[:, :, VALUE]
    ms = pooled[:, :, MS]
    calm = v <= LIMIT
    yes = pooled[:, :, UPPER] <= LIMIT
    good = yes & calm
    bad = yes & ~calm
    # Generate small matrices of request multiplicities to keep RAM bounded.
    metrics = np.column_stack([v, ms, calm, yes, good, bad])
    rng = np.random.default_rng(SEED)
    carried = []
    for start in range(0, REPS, 100):
        count = min(100, REPS-start)
        weights = []
        for part in parts:
            n = len(part['table'])
            r = rng.integers(n, size=(count, (n+BLOCK-1)//BLOCK, 1))
            ids = ((r + np.arange(BLOCK)) % n).reshape(count, -1)[:, :n]
            w = np.zeros((count, n), dtype=float)
            np.add.at(w, (np.arange(count)[:, None], ids), 1)
            weights.append(w)
        carried.append(np.column_stack(weights) @ metrics)
    sims = np.vstack(carried)
    raw = metrics.sum(0, keepdims=True)
    v, ms, calm, yes, good, bad = np.split(np.vstack((raw, sims)), 6, axis=1)
    def diff(a):
        return a[:, REF:REF+1] - a
    rate = np.divide(bad * 100, yes, out=np.full_like(bad, np.nan), where=yes > 0)
    values = dict(gain_difference_pp=-100*diff(v)/v[:, :1],
                  rms_reduction_relative_pct=-100*diff(v)/v,
                  mean_wait_difference_ms=diff(ms)/len(pooled), suitable_difference=diff(calm),
                  good_difference=diff(good), wrong_difference=diff(bad), wrong_rate_difference_pp=diff(rate))
    result = {m: {} for m in METHODS[:-1]}
    for quantity, cols in values.items():
        for j, name in enumerate(METHODS[:-1]):
            finite = cols[1:, j][np.isfinite(cols[1:, j])]
            interval = np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else [None, None]
            result[name][quantity] = dict(delta=float(cols[0,j]), interval95=interval, finite=len(finite))
    return result


def sensitivity(parts):
    """Drop all segments of one voyage together. No pseudo-independent suffixes."""
    per_trip, drop_trip = {}, {}
    for trip in sorted(set(r['voyage'] for r in parts)):
        per_trip[trip] = summarize(np.concatenate([r['table'] for r in parts if r['voyage'] == trip]))
        drop_trip[trip] = summarize(np.concatenate([r['table'] for r in parts if r['voyage'] != trip]))
    return dict(per_trip=per_trip, leave_one_trip_out=drop_trip)


def export(out, runs):
    # Location-free summaries only. No timestamps, traces of movement, or raw IMU.
    with (out/'paired.csv.gz').open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as f:
        with io.TextIOWrapper(f, encoding='utf-8', newline='') as txt:
            writer = csv.writer(txt, lineterminator='\n')
            writer.writerow(['group','segment','index','method','slot','selected_rms','delay_ms',
                             'gru_estimate','gru_upper','last_norm','gru_yes','last_yes'])
            for part in runs:
                for i, items in enumerate(part['table']):
                    for method, values in zip(METHODS, items):
                        writer.writerow([part['group'],part['name'],i,method,int(values[J]),*values[1:],
                                         int(values[UPPER] <= LIMIT),int(values[LAST] <= LIMIT)])


def main(root, out):
    sys.path.insert(0, str(root))
    from src import evaluate10 as ev
    check(ev.ROOT.resolve() == root, 'unexpected source')
    seen = inputs(root)
    contest = Contest(root)
    runs = []
    for group, key, data in segments(root, ev):
        runs.append(replay(contest, ev, group, key, data))
        print(group, key, len(data[0]), flush=True)
    report = dict(source_sha256=sha(Path(__file__)), numpy=np.__version__, ort=onnxruntime.__version__,
                  python=platform.python_version(), hardware=platform.machine(), reps=REPS, block=BLOCK,
                  seed=SEED, threshold=LIMIT, names=NAMES, main_board_max_abs=verify_board(root, runs),
                  previous_gain_max_abs_pp=verify_previous(root, runs))
    per_trip = {}
    for group, count in [('main',3286), ('fresh',481)]:
        parts = [r for r in runs if r['group'] == group]
        table = np.concatenate([r['table'] for r in parts])
        check(len(table) == count, 'request count')
        report[group] = dict(summary=summarize(table), paired=paired_intervals(parts))
        per_trip[group] = sensitivity(parts)
    check(inputs(root) == seen, 'input changed')
    out.mkdir(parents=True, exist_ok=False)
    write(out/'input_manifest.json', seen)
    write(out/'summary.json', report)
    write(out/'by_voyage.json', per_trip)
    export(out, runs)
    print('OK', out, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=HERE.parents[2]/'takimlar'/'bahriyazilim')
    p.add_argument('--out', type=Path, default=HERE/'sonuc')
    a = p.parse_args()
    main(a.root.resolve(), a.out.resolve())
