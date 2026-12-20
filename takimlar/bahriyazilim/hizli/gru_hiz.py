"""Paired CPU microbenchmark for STABIL's frozen GRU. No network/device access.

Run from the unpacked STABIL stage: python3 -B gru_hiz.py --out hiz-383
Measurements start with a single 20 x 3 history already in memory, stop on a
standard slot-zero decision and never use outcomes. No forecasts are reused.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import onnxruntime as ort

LOCKS = {
    'model/gru09.onnx': '4ae4be1151a82b3a1ec8c261de032fc9e793a789c7957e7bf64dfc150718da16',
    'model/choice09.json': '0f23692a463ae170e5272abad527305d65e69c914d741dd83136d72bca5850f5',
    'src/predict09.py': 'cc6e5b05d670f33fb536a2b21683ca551f43fdbf81f6f923cc6aa37cfb522b36',
    'src/features09.py': 'bd6f03f1f35d53c1af0a9b6f5f688445f6964a498f437a112d6a95975b6ec66d',
    'src/mission10.py': '04f2f43757b6f855b09f6d8389b2649afd979c24bbdb759c40b1243f51cb751a',
    'src/mission09.py': '1e4cd9c40d16ccc51020bd629b2815cc4ce2ffc3820a73ac486878b94259da7a',
    'data/refine110/manifest.json': 'f3d8911f022a7b6b541b6bef503dcb0eae473d237be0f6753cb82eeacee314ad',
}
# Baseline is exactly predict09.Candidate. All cases use CPUExecutionProvider.
CASES = ('one', 'default', 'one_io', 'one_vec', 'one_vec_io')
CLOCK = time.perf_counter_ns
RTOL, ATOL = 1e-6, 1e-6


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def histories(root):
    for name, checksum in LOCKS.items():
        if digest(root/name) != checksum:
            raise ValueError('different source or model: '+name)
    data = root/'data/refine110'
    groups, blocks = {}, []
    for key, entry in json.loads((data/'manifest.json').read_text()).items():
        if key.startswith('fast-'):  # extra overlapping cuts, excluded a priori
            continue
        f = data/(key+'.npz')
        if digest(f) != entry['sha256']:
            raise ValueError('different archive: '+key)
        with np.load(f, allow_pickle=False) as z:
            # Match training.board_final21.inputs. Only the gyro prefix is used.
            x = z['x'][:, :200, :3].astype(np.float64)
        n = entry['n']
        if x.shape != (n, 200, 3) or not np.isfinite(x).all():
            raise ValueError('bad input: '+key)
        blocks.append(x.reshape(n, 20, 10, 3).mean(2).astype(np.float32))
        groups[key] = n
    g = np.ascontiguousarray(np.concatenate(blocks))
    if g.shape != (1387, 20, 3):
        raise RuntimeError(g.shape)
    g.setflags(write=False)
    return g, groups


class BatchedLags:
    """Compute all four lags at once, never batching separate requests."""
    def __init__(self, dest):
        self.dest = dest
        lags = np.arange(20)[:, None] - np.array([1, 2, 4, 8])
        self.indices = np.maximum(lags, 0)
        self.missing = lags < 0

    def __call__(self, g):
        g = np.asarray(g, dtype=np.float32)
        if g.shape != (20, 3) or not np.isfinite(g).all():
            raise ValueError('invalid history')
        power = (g*g).sum(axis=1)
        scale = np.sqrt(.04 + power.mean(keepdims=True))
        a = g / scale
        prior = a[self.indices]
        diff = a[:, None, :] - prior
        buf = self.dest[0]
        buf[:, 0] = np.sqrt(power) / scale
        buf[:, 1] = np.log(scale)
        pairs = buf[:, 2:].reshape(20, 4, 2)
        pairs[:, :, 0] = (a[:, None, :] * prior).sum(axis=-1)
        pairs[:, :, 1] = np.sqrt((diff*diff).sum(axis=-1))
        pairs[self.missing] = 0
        np.clip(buf, -6, 6, out=buf)
        return self.dest, scale


class TimedNet:
    """Wrap one invocation. CPU I/O tensors live as long as the binding."""
    def __init__(self, session, bound):
        self.net = session
        self.x = np.empty((1, 20, 10), dtype=np.float32)
        self.y = np.empty((1, 10), dtype=np.float32)
        self.calls = 0
        self.io = None
        if session.get_providers() != ['CPUExecutionProvider']:
            raise RuntimeError(session.get_providers())
        if bound:
            self.io = session.io_binding()
            self.io.bind_cpu_input('x', self.x)
            self.io.bind_output('speed', 'cpu', 0, np.float32, self.y.shape, self.y.ctypes.data)

    def run(self, names, feed):
        started = CLOCK()
        if self.io is None:
            result = self.net.run(names, feed)
        else:
            if feed['x'] is not self.x:
                np.copyto(self.x, feed['x'], casting='no')
            self.net.run_with_iobinding(self.io)
            result = [self.y]
        self.inference_ns = CLOCK() - started
        self.calls += 1
        self.raw = result[0]  # read only after each timed decision for verification
        return result


class VectorCandidate:
    """Same single-weight, single-head output and validity constraints."""
    def __init__(self, cfg, net):
        self.cfg, self.net = cfg, net
        if cfg['weights'] != {'gru': 1.0}:
            raise ValueError('unexpected mixture')
        self.features = BatchedLags(net.x)

    def scores(self, g):
        x, scale = self.features(g)
        y = self.net.run(None, {'x': x})[0] * scale
        if y.shape != (1, 10) or not np.isfinite(y).all():
            raise ValueError('bad output')
        return y[0], float(scale[0])


def run_case(root, method, histories, warmup):
    from src.predict09 import Candidate
    from src.mission10 import Planner
    candidate = Candidate()
    if method == 'default':
        candidate.forecast.nets['gru'] = ort.InferenceSession(
            str(root/'model/gru09.onnx'), providers=['CPUExecutionProvider'])
    engine = TimedNet(candidate.forecast.nets['gru'], method.endswith('_io'))
    opts = engine.net.get_session_options()
    candidate.forecast.nets['gru'] = engine
    if '_vec' in method:
        candidate = VectorCandidate(candidate.cfg, engine)
    planner = Planner(candidate)
    if planner.profile.budget != 1.5 or planner.profile.cap != 9:
        raise ValueError('unexpected profile')
    n = len(histories)
    # Independent slot 0 with empty calibration. evaluate() never updates its
    # residuals. Explicit reset avoids carrying even a pending scale across trials.
    for g in histories[:warmup]:
        planner.reset()
        if planner.evaluate(g, 0)['fallback']:
            raise RuntimeError('warmup fallback')
    values = np.empty((n, 22), dtype=np.float64)
    times = np.empty((n, 2), dtype=np.int64)
    decisions = []
    for i, g in enumerate(histories):
        planner.reset()
        t = CLOCK()
        row = planner.evaluate(g, 0)
        elapsed = CLOCK()-t
        if row['fallback'] or row['past'] != 0 or engine.calls != warmup+i+1:
            raise RuntimeError('fallback or wrong call count')
        times[i] = (elapsed, engine.inference_ns)
        values[i, :10] = engine.raw[0]
        values[i, 10:20] = row['forecast']
        values[i, 20:] = (row['upper'], row['dynamics'])
        decisions.append((row['state'], row['decision'], row['cause'], row['reason']))
    if not np.isfinite(values).all() or (times <= 0).any():
        raise ValueError('non-finite outputs or timer error')
    return values, decisions, times, {
        'inter_op_requested':opts.inter_op_num_threads, 'intra_op_requested':opts.intra_op_num_threads,
        'provider':engine.net.get_providers(), 'forward_calls':engine.calls-warmup}


def describe(ns):
    micro = ns.astype('d') / 1000
    return {k:round(float(z), 3) for k,z in zip(
        ('p50', 'p95', 'p99', 'max'), np.percentile(micro, [50, 95, 99, 100]))}


def benchmark(args):
    root = args.root.resolve()
    g, groups = histories(root)
    sys.path.insert(0, str(root))
    from src.features09 import features
    fast = BatchedLags(np.empty((1,20,10), dtype='f'))
    # Verify the alternative transform before timing. Nothing derived is reused.
    max_feature_abs = 0.0
    for h in g:
        a, b = features(h[None])
        c, d = fast(h)
        max_feature_abs = max(max_feature_abs, float(abs(a-c).max()), abs(float(b[0,0])-float(d[0])))
    if max_feature_abs > ATOL:
        raise RuntimeError('feature mismatch')
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    result = dict(scope='archived, independent first slot only, no residual updates',
        timing='20x3 gyro history through standard Planner.evaluate to slot 0 decision, microseconds',
        exclusions='I/O, initial 100 Hz aggregation, session setup, reset, warmup, sensor wait',
        hardware=platform.machine(), system=platform.system(), python=platform.python_version(),
        numpy=np.__version__, ort=ort.__version__, logical_cpus=os.cpu_count(),
        threads={k:os.getenv(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        code_sha256=digest(Path(__file__)), inputs=LOCKS, histories_sha256=hashlib.sha256(g.tobytes()).hexdigest(),
        n=len(g), groups=groups, warmup=args.warmup, rounds=args.rounds, batch=1,
        feature_abs_max=max_feature_abs, atol=ATOL, rtol=RTOL, order=[], cases={})
    # Retain arrays only as an audit target. They never enter an inference.
    timings = {key:[] for key in CASES}
    base = decisions = None
    with (out/'times.csv').open('w', newline='') as file:
        csvout = csv.writer(file)
        csvout.writerow(['round','case','index','decision_ns','ort_call_ns'])
        for i in range(args.rounds):
            # Five rounds put each method in every position once.
            shift = (2 * i) % len(CASES)
            order = CASES[shift:] + CASES[:shift]
            result['order'].append(order)
            for name in order:
                gc.collect()
                vals, dec, times, details = run_case(root, name, g, args.warmup)
                if base is None:
                    assert name == 'one'
                    base, decisions = vals, dec
                    result['decision_counts'] = {k:sum(d[1]==k for d in dec) for k in ['oner','bekle','temkinli']}
                    result['decision_sha256'] = hashlib.sha256(json.dumps(dec).encode()).hexdigest()
                diff = abs(vals-base)
                close = np.isclose(vals,base,rtol=RTOL,atol=ATOL)
                mismatches = sum(x != y for x,y in zip(dec,decisions))
                audit = dict(decision_us=describe(times[:,0]), ort_call_us=describe(times[:,1]),
                             mismatch=mismatches, unequal_rows=int(np.any(diff>0,axis=1).sum()),
                             outside_tolerance=int(np.any(~close,axis=1).sum()),
                             max_abs_raw=float(diff[:,:10].max()), max_abs_speed=float(diff[:,10:20].max()),
                             max_abs_bound=float(diff[:,20:].max()),
                             predictions_sha256=hashlib.sha256(vals.tobytes()).hexdigest())
                result['cases'].setdefault(name,dict(details,runs=[]))['runs'].append(audit)
                timings[name].append(times)
                csvout.writerows((i+1,name,j,int(a),int(b)) for j,(a,b) in enumerate(times))
                file.flush()
                print(i+1,name,audit['decision_us'],'decision mismatches',mismatches,flush=True)
    reference = np.concatenate(timings['one'])[:,0]
    for name, report in result['cases'].items():
        t = np.concatenate(timings[name])
        report.update(decision_us=describe(t[:,0]),ort_call_us=describe(t[:,1]),
            matched=all(x['mismatch']==x['outside_tolerance']==0 for x in report['runs']),
            bit_equal=all(x['predictions_sha256']==result['cases']['one']['runs'][0]['predictions_sha256']
                          for x in report['runs']),
            p50_speedup=float(np.median(reference)/np.median(t[:,0])),
            p95_speedup=float(np.percentile(reference,95)/np.percentile(t[:,0],95)))
    result['passed']=all(r['matched'] for r in result['cases'].values())
    result['times_sha256']=digest(out/'times.csv')
    (out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    if not result['passed']:
        raise RuntimeError('non-equivalent outputs, see summary.json')


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path.cwd())
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--rounds',type=int,default=5)
    ap.add_argument('--warmup',type=int,default=64)
    options=ap.parse_args()
    if not (1<=options.rounds<=20 and 1<=options.warmup<=1387):
        ap.error('rounds 1..20, warmup 1..1387')
    benchmark(options)
