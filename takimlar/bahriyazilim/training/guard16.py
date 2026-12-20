"""Rehearse the V1.6 application guard with archived inputs, never live actuation.

Run from the team directory: python -B -m training.guard16 --wall --out new.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import onnxruntime as ort

from src.guard16 import GuardedPlanner, DEADLINE_NS, MIN_STEP_NS, PREP_NS
from src.stop16 import Planner, ROOT
from .replay16 import ALL, POHANG, check, streams


DOC = ROOT/'docs/v16'
MS = 1_000_000
PERIOD = 100*MS
ZERO = np.zeros(3, dtype='f')


class Clock:
    """Deterministic replay time. Never used in the wall-clock probe."""
    now = 0

    def __call__(self):
        return self.now


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def signature(row):
    return (row['slot'], row['decision'], row['estimate'], row['upper'])


def nominal(guard, raw, clock, x, y, start):
    """One original request. Only genuine IMU history is visible to inference.

    Compact archives omit inactive intervals. Use explicit idle padding *after*
    the final selection and overwrite it with 20 real blocks before the next
    call to the model. Only the true t+2 RMS is passed to either calibrator.
    """
    chosen = None
    seen = 0
    for block in range(50):
        seq = start+block
        clock.now = seq*PERIOD
        if chosen is None:
            g = x[block]
            rms = math.hypot(*g)  # unused unless a pending ticket is present
        else:
            g = ZERO
            rms = float(y[chosen['slot']]) if seq == chosen['target_seq'] else 0.
        event = guard.push(seq, clock.now, g, rms)
        require(not event.get('fallback'), 'unexpected guard cancellation')
        if block < 19 or chosen is not None:
            require(event['state'] == 'idle', 'inference during warmup or padding')
            if 'observed_seq' in event:
                require(seq == chosen['target_seq'], 'feedback arrived at wrong block')
                raw.cal.observe(chosen['estimate'], rms)
                seen += 1
            continue
        j = block-19
        ref = raw.evaluate(x[j:j+20], j)
        require(not ref['fallback'] and ref['state'] == event['state']
                and signature(event) == signature(ref), 'raw and guarded decisions differ')
        if event['state'] == 'selected':
            require(guard.take(event) == (ref['decision'] == 'oner'), 'handoff mismatch')
            require(event['target_seq'] == seq+2, 'target mismatch')
            chosen = event
    require(chosen is not None and seen == 1 and guard.due is None
            and tuple(raw.cal.res) == guard.residuals, 'delayed feedback mismatch')
    return chosen


def all_requests(net, choices):
    clock = Clock()
    guard = GuardedPlanner(clock_ns=clock, net=net)
    raw = Planner(net=net)
    result = {}
    for group in ALL:
        n = approved = 0
        for key, ix, g, y, dt in streams(group):
            check(ix, g, y, dt)
            expected = choices[f'stop.{group}.{key}']
            require(len(expected) == len(ix), 'missing frozen choices')
            for i, origin in enumerate(ix):
                if not i or (key not in POHANG and origin-ix[i-1] != 50):
                    raw.reset()
                    guard.reset()
                event = nominal(guard, raw, clock, g[i], y[i], i*50)
                yes = event['decision'] == 'oner'
                require(tuple(expected[i]) == (origin, event['slot'], int(yes)), 'frozen choice drift')
                n += 1
                approved += int(yes)
        result[group] = dict(matched=n, approved=approved)
        print('nominal', group, n, approved, flush=True)
    require(sum(v['matched'] for v in result.values()) == 7977, 'incomplete normal replay')
    return result


def continuous(net, choices):
    """Actual recorded block times and RMS, no padding. Also inject collisions."""
    requests = collisions = feedback = blocks = 0
    max_ns = 0
    with np.load(DOC/'predictability/blocks.npz', allow_pickle=False) as z:
        for i in range(1, 6):
            clock = Clock()
            app = GuardedPlanner(net=net, clock_ns=clock)
            raw = Planner(net=net)
            end, g, rms = (z[f'{i}_{k}'] for k in ('end', 'g', 'speed'))
            expected = choices[f'stop.prior.DMIAN-{i:02d}']
            starts = {int(r[0]): tuple(r[1:]) for r in expected}
            require(len(end) == len(g) == len(rms), 'sensor truncation')
            for seq, (t, gyro, v) in enumerate(zip(end, g, rms)):
                clock.now = round(float(t)*1e9)
                want = seq in starts
                overlap = raw.slot is not None or app.due is not None and seq < app.due
                reference = raw.push(float(t), gyro, float(v), want)
                event = app.push(seq, clock.now, gyro, float(v), want or overlap)
                blocks += 1
                require(not event.get('fallback') and event['state'] == reference['state'], 'stream state drift')
                require((event['incoming'] == 'busy') == overlap, 'second request not isolated')
                collisions += int(overlap)
                feedback += int('observed_seq' in event)
                if event['state'] in ('selected', 'wait'):
                    require(signature(reference) == signature(event), 'stream prediction drift')
                if event['state'] == 'selected':
                    yes = event['decision'] == 'oner'
                    require((event['slot'], int(yes)) == starts[seq-event['slot']], 'continuous choice drift')
                    require(app.take(event) == yes, 'continuous handoff drift')
                    max_ns = max(max_ns, event['elapsed_ns'])
                    requests += 1
            require(tuple(raw.cal.res) == app.residuals and app.due is None, 'continuous feedback drift')
    require(requests == feedback == 173 and collisions > 0, 'incomplete continuous replay')
    return dict(blocks=blocks, matched=requests, confirmed=feedback,
                additional_requests_rejected=collisions, max_recorded_elapsed_ns=max_ns)


def fixture():
    """Known decision at the last slot, used only for boundary tests."""
    key, ix, g, y, _ = next(streams('legacy'))
    require(key == '04', 'expected Pohang 04')
    i, = np.flatnonzero(ix == 1167)
    return g[i], float(y[i, 8])


class Malfunction:
    """Real ORT wrong-rank input, or a deterministic simulated runtime overrun."""
    def __init__(self, net, clock, native, extra):
        self.net = net
        self.seed = net.seed
        self.clock = clock
        self.native = native
        self.extra = extra
        self.calls = 0

    def infer(self, x):
        self.calls += 1
        if self.native and self.calls == 1:
            self.net.engine.run(None, {'x': np.zeros((1, 16), 'f')})
            raise RuntimeError('wrong-rank input was accepted')
        result = self.net.infer(x)
        if self.calls == 9:
            self.clock.now += self.extra
        return result


def failures(net):
    history, target = fixture()
    result = {}
    cases = (
        ('jitter', 120*MS, 0, 'deadline'),
        ('inference_overrun', 111*MS, 12*MS+1, 'deadline'),
        ('lost_reserve', PERIOD, MIN_STEP_NS-PREP_NS+1, 'preparation'),
        ('native_ort', PERIOD, 0, 'inference_fault'),
    )
    for name, step, extra, reason in cases:
        clock = Clock()
        bad = Malfunction(net, clock, name == 'native_ort', extra)
        app = GuardedPlanner(clock_ns=clock, net=bad)
        fault = retry = None
        for i in range(100):
            j = i % 50
            clock.now = i*step if i < 50 else 50*step + j*PERIOD
            gyro = history[j] if j < 28 else ZERO
            rms = (target if i == 79 else 99.) if j == 29 else math.hypot(*gyro)
            row = app.push(i, clock.now, gyro, rms)
            if row['state'] == 'aborted':
                require(fault is None and row['reason'] == reason and app.due is None
                        and row['decision'] == 'temkinli', 'wrong fault handling')
                fault = row
            if i < 50:
                require(not app.residuals and row['state'] != 'selected', 'stale label was used')
            elif row['state'] == 'selected':
                require(row['slot'] == 8 and app.take(row), 'did not recover')
                retry = row
        require(fault and retry and len(app.residuals) == 1 and app.due is None, 'recovery failure')
        if name == 'native_ort':
            require(fault['exception'] == 'InvalidArgument', 'native exception not observed')
        result[name] = dict(reason=reason, exception=fault.get('exception'), elapsed_ns=fault['elapsed_ns'],
                            rejected=True, recovered=True, confirmed_after_retry=1)
    return result


def wall(net):
    """Time-paced archive, including one real queue delay. No IMU or network."""
    history, target = fixture()
    report = {}
    for name, pause in [('on_time', 0.), ('queue_stall', .035)]:
        app = GuardedPlanner(net=net)
        start = time.monotonic_ns()
        last = None
        for j in range(30):
            time.sleep(max(0., (start+j*PERIOD-time.monotonic_ns())/1.e9))
            end = time.monotonic_ns()
            if j == 27 and pause:
                time.sleep(pause)
            gyro = history[j] if j < 28 else ZERO
            rms = target if j == 29 else math.hypot(*gyro)
            row = app.push(j, end, gyro, rms)
            returned = time.monotonic_ns()
            if row['state'] == 'reset':
                raise RuntimeError('wall-clock stream interruption')
            if row['state'] in ('aborted', 'selected'):
                allowed = app.take(row)
                last = dict(state=row['state'], reason=row['reason'], slot=row['slot'], allowed=allowed,
                            checked_elapsed_ns=row['elapsed_ns'], returned_elapsed_ns=returned-row['request_end_ns'],
                            returned_since_close_ns=returned-end, injected_pause_s=pause)
                if allowed:
                    require(returned <= row['release_by_ns'], 'accepted after return deadline')
        require(last is not None and last['allowed'] == (not pause)
                and len(app.residuals) == int(not pause), 'wall-clock probe failed')
        report[name] = last
    return report


def run(include_wall=False):
    net = Planner().net
    with np.load(DOC/'choices.npz', allow_pickle=False) as choices:
        summary = dict(nominal_replay=all_requests(net, choices),
                       continuous_replay=continuous(net, choices), fault_injection=failures(net))
    if include_wall:
        summary['paced_recording'] = wall(net)
    files = ['src/guard16.py', 'training/guard16.py', 'src/stop16.py', 'model/v16/decision.json',
             'docs/v16/choices.npz', 'docs/v16/predictability/blocks.npz']
    summary['sha256'] = {k: hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in files}
    summary['platform'] = dict(machine=platform.machine(), python=platform.python_version(),
                               runtime=ort.__version__, numpy=np.__version__)
    summary['limits'] = dict(deadline_ns=DEADLINE_NS, minimum_step_ns=MIN_STEP_NS, prep_ns=PREP_NS)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--wall', action='store_true', help='also run a ~6 s paced archive on the device clock')
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error('use a new output file')
    output = json.dumps(run(args.wall), indent=2, allow_nan=False)+'\n'
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x', encoding='utf-8') as f:
            f.write(output)
    print(output)
