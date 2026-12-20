"""STABIL. Drop-in CPU Candidate, with a separate six-run chronological benchmark.

Run beside gru_hiz.py with python3 -B gru_tam.py --out tam-383
When imported directly, put both modules and the STABIL root on sys.path.
No batching across requests, no stored predictions and no rule or GRU changes.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
import threading
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from gru_hiz import BatchedLags, LOCKS, digest

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, required=True, help='new output directory')
    parser.add_argument('--extra', action='store_true', help='also audit 481+173 extra local requests under data/')
    args = parser.parse_args()
    sys.path.insert(0, str(args.root.resolve()))

from src import evaluate10 as official


class Candidate(official.Candidate):
    """Single-stream CPU GRU, one contiguous input/output pair per instance."""
    def __init__(self, settings=None):
        super().__init__(settings)
        if self.cfg['weights'] != {'gru': 1.0}:
            raise ValueError('expected GRU only')
        self._net = self.forecast.nets['gru']
        if self._net.get_providers() != ['CPUExecutionProvider']:
            raise RuntimeError('expected CPU only')
        self._net.disable_fallback()
        self._guard = threading.Lock()
        self._x = np.empty((1, 20, 10), dtype=np.float32)
        self._y = np.empty((1, 10), dtype=np.float32)
        self._lags = BatchedLags(self._x)
        self._binding = self._net.io_binding()
        self._binding.bind_cpu_input('x', self._x)
        self._binding.bind_output('speed', 'cpu', 0, np.float32, self._y.shape, self._y.ctypes.data)
        self.calls = 0

    def scores(self, g):
        with self._guard:
            _, scale = self._lags(g)
            # Poison the output first. Any failed write must fail the decision.
            self._y.fill(np.nan)
            self._net.run_with_iobinding(self._binding)
            self.calls += 1
            # New array, because callers may retain it across future slots.
            y = self._y[0] * scale
            s = float(scale[0])
            if not (math.isfinite(s) and s > 0 and np.isfinite(y).all()):
                raise ValueError('invalid GRU output')
            return y, s


Aday = Candidate
CASES = {'baseline': official.Candidate, 'candidate': Candidate}
LOCKED = {k: v for k, v in LOCKS.items() if not k.startswith('data/')}
LOCKED.update({
    'src/evaluate10.py': '83510b177d4c4079e0588deece70d603790a15dfc5828389399ada835ed34dfd',
    'src/final08.py': '819b3801b98296cee14a69d00a75785a0cb8983939e886ec8eefbbd82eac377b',
    'src/gate08.py': '0b6391e5b5d256613fdd4202a917d03b08703b706667dee07bad8f8813251329',
    'src/reliable.py': '18560838f4226e96a07329e5c39217185752e8a71b7a5e856e5f6c163afde588',
    'model/task.npz': 'f873821db897ae2223c7f886d570b1fe3245b0454cd95d6abf73943c0d3bc8f1',
})


def require(ok, note):
    if not ok:
        raise RuntimeError(note)


def safe_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')


def manifest(root, extra):
    require(root.resolve() == official.ROOT.resolve(), 'wrong STABIL root')
    for key, expected in LOCKED.items():
        require(digest(root / key) == expected, 'source or model changed: ' + key)
    sources = [Path(__file__), Path(__file__).with_name('gru_hiz.py')]
    files = sorted((root / 'test-seti').glob('**/*.npz'))
    if extra:
        for pattern in ('dm09-*.npz', 'blind10-*.npz'):
            files.extend(sorted((root / 'data').glob(pattern)))
    dataset = {str(path.relative_to(root)): digest(path) for path in files}
    return dict(fixed=LOCKED, scripts={p.name: digest(p) for p in sources},
                npz_files=len(files), npz_manifest_sha256=hashlib.sha256(safe_json(dataset).encode()).hexdigest())


def compare(rows, ref):
    """Compare every committed field. Only elapsed CPU times are excluded."""
    require(len(ref) == len(rows), 'request count changed')
    delta = {}
    counts = {}
    for row, base in zip(rows, ref):
        require(row.keys() == base.keys(), 'changed result schema')
        for key, value in row.items():
            if key == 'ms':
                continue
            other = base[key]
            if isinstance(value, (float, int)):
                require(math.isfinite(value) and math.isfinite(other), key)
                delta[key] = max(delta.get(key, 0), abs(value - other))
            counts[key] = counts.get(key, 0) + int(value != other)
    return dict(requests=len(rows), changed=counts, max_abs=delta)


def decisions(out):
    result = json.loads((out/'kararlar.json').read_text())
    rows = result['rows']
    require(len(rows) == 3286, 'expected 3286 standard requests')
    require(result['motor'] == 'cpu', 'motor')
    calls = 0
    for r in rows:
        require(r['profile'] == 'standard' and 0 <= r['slot'] <= 9, 'profile or slot')
        require(r['cause'] != 'model_fault' and r['reason'] != 'model_fault', 'fallback')
        require(r['decision'] in ('oner', 'temkinli'), 'decision')
        calls += r['slot'] + 1
    return result, calls


def timed_run(test, out, label, run, warmup, writer):
    start = perf_counter_ns()
    model = CASES[label]()
    setup = (perf_counter_ns() - start) * 1e-6
    net = model.forecast.nets['gru']
    require(net.get_providers() == ['CPUExecutionProvider'], 'expected CPU only')
    require(net.get_session_options().intra_op_num_threads == 1, 'thread count')
    for g in warmup:
        model.scores(g)
    start = perf_counter_ns()
    metric = official.evaluate(test, out, model=model)
    wall = (perf_counter_ns() - start) * 1e-6
    result, calls = decisions(out)
    if label == 'candidate':
        require(model.calls == len(warmup) + calls, 'one ORT call per slot required')
    require(not model.fallback and net.get_providers() == ['CPUExecutionProvider'], 'provider fallback')
    rows = result['rows']
    ms = np.array([r['ms'] for r in rows], dtype=float)
    require(np.all(np.isfinite(ms)) and min(ms) > 0, 'invalid request timings')
    for i, row in enumerate(rows):
        writer.writerow([run, label, i, row['slot'], row['decision'], row['ms']])
    stats = dict(round=run, variant=label, setup_ms=setup, evaluate_wall_ms=wall,
                 decisions_ms=float(ms.sum()), mean_ms=float(ms.mean()), p50_ms=float(np.median(ms)),
                 p95_ms=float(np.percentile(ms, 95)), p99_ms=float(np.percentile(ms, 99)),
                 requests=len(rows), slots=calls, fallback=0)
    require(stats['mean_ms'] == metric['gecikme_ort_ms'] and
            stats['p95_ms'] == metric['gecikme_p95_ms'], 'timing discrepancy')
    stats['official'] = metric
    print('round', run, label, 'mean/p95/wall ms:', stats['mean_ms'], stats['p95_ms'], wall, flush=True)
    return stats, result


class Twin(official.Candidate):
    """Untimed lockstep check on every visited history including all wait slots."""
    def __init__(self):
        super().__init__()
        self.other = Candidate()
        require(self.other.cfg == self.cfg, 'model settings changed')
        self.gaps = np.zeros(10, dtype=float)
        self.scale_gap = 0.
        self.different_calls = 0

    def scores(self, g):
        y, s = super().scores(g)
        other_y, other_s = self.other.scores(g)
        self.gaps = np.maximum(self.gaps, np.abs(y.astype(float) - other_y))
        self.scale_gap = max(self.scale_gap, abs(s - other_s))
        self.different_calls += int(not np.array_equal(y, other_y) or s != other_s)
        return y, s

    def audit(self, calls):
        require(self.other.calls == calls, 'unverified slot')
        return dict(scored_slots=calls, changed_slots=self.different_calls,
                    max_abs_by_horizon=self.gaps.tolist(), max_abs_scale=self.scale_gap)


def extra_audit(root):
    report = {}
    for label, keys, expected in [('blind10', official.UNSEEN, 481), ('dm09', range(1, 6), 173)]:
        twin = Twin()
        model = Candidate()
        left, right = [], []
        for key in keys:
            path = root/'data'/f'{label}-{key}.npz'
            with np.load(path, allow_pickle=False) as archive:
                data = tuple(archive[k] for k in ('ix', 't', 'g', 'speed'))
            left.extend(official.measure(twin, str(key), data))
            right.extend(official.measure(model, str(key), data))
        require(len(left) == expected, label)
        report[label] = dict(compare(left, right), scores=twin.audit(sum(r['slot'] + 1 for r in left)))
    return report


def main(root, out, extra):
    test = root / 'test-seti'
    inputs = manifest(root, extra)
    out.mkdir(parents=True, exist_ok=False)
    # Warm both implementations on the same 32 gyro prefixes, no outcomes or calibration.
    warmup = official.load(test, '04')[2][:32, :20]
    report = dict(machine=platform.machine(), os=platform.system(), python=platform.python_version(),
                  ort=ort.__version__, numpy=np.__version__, provider='CPUExecutionProvider',
                  threads=1, warmup=len(warmup), hashes=inputs, tests=[], checks={},
                  scope='src.evaluate10.evaluate. Per-request choose includes all waits and decisions, excludes sensor time and delayed observe. Wall includes I/O, observe, metrics and JSON, excludes warmup and setup.')
    orders = [('baseline', 'candidate'), ('candidate', 'baseline'), ('baseline', 'candidate')]
    ref = None
    matched = True
    with (out/'times.csv').open('x', newline='') as fd:
        writer = csv.writer(fd)
        writer.writerow(['round', 'variant', 'request_index', 'slot', 'decision', 'ms'])
        for i, order in enumerate(orders, 1):
            for name in order:
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    stats, current = timed_run(test, Path(tmp), name, i, warmup, writer)
                if ref is None:
                    ref = current
                    report['groups'] = ref['groups']
                diff = compare(current['rows'], ref['rows'])
                stats['comparison'] = diff
                stats['groups_model_motor_exact'] = all(current[k] == ref[k] for k in ('groups','model','motor'))
                matched &= (not any(diff['changed'].values()) and stats['groups_model_motor_exact'])
                report['tests'].append(stats)
                fd.flush()
                write(out / 'rounds.json', report['tests'])
    # Never wrap or monitor scores inside a timed evaluation.
    twin = Twin()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        official.evaluate(test, Path(tmp), model=twin)
        checked, count = decisions(Path(tmp))
    report['checks']['standard'] = dict(compare(checked['rows'], ref['rows']), scores=twin.audit(count))
    if extra:
        report['checks'].update(extra_audit(root))
    for val in report['checks'].values():
        matched &= not any(val['changed'].values()) and not val['scores']['changed_slots']
    fields = ['evaluate_wall_ms', 'decisions_ms', 'mean_ms', 'p50_ms', 'p95_ms', 'p99_ms']
    trials = {label: [v for v in report['tests'] if v['variant'] == label] for label in CASES}
    report['median_over_rounds'] = {k: {f: float(np.median([row[f] for row in values])) for f in fields}
                                   for k, values in trials.items()}
    report['paired_speedup'] = {f: [a[f] / b[f] for a, b in zip(trials['baseline'], trials['candidate'])]
                                for f in fields}
    report['median_paired_speedup'] = {k:float(np.median(v)) for k,v in report['paired_speedup'].items()}
    report['exact'] = bool(matched)
    report['requests_checked'] = sum(v['requests'] for v in report['checks'].values())
    report['times_sha256'] = digest(out / 'times.csv')
    require(inputs == manifest(root, extra), 'inputs changed while measuring')
    write(out / 'summary.json', report)
    print('exact', matched, 'requests', report['requests_checked'], 'median paired speedups', report['median_paired_speedup'], flush=True)
    require(matched, 'differences detected, see summary.json')


if __name__ == '__main__':
    main(args.root.resolve(), args.out.resolve(), args.extra)
