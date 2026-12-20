"""Offline data integrity tests. The optional --prior audit runs no predictor."""
import argparse
import json
from collections import Counter
from pathlib import Path
import sys
import struct

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from training.novel18 import streams, packets, windows


def expect_error(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError('bad input accepted')


def validate_cases():
    # One complete big-endian MTData2 packet, then corrupted variants.
    payload = b''.join(
        struct.pack('>HB', k, len(raw)) + raw for k, raw in (
            (0x1020, struct.pack('>H', 5)), (0x1060, struct.pack('>I', 20)),
            (0xE020, struct.pack('>I', 0)), (0x8023, struct.pack('>3d', 1., -2., 3.))))
    frame = bytes([250, 255, 54, len(payload)]) + payload
    frame += bytes([-sum(frame[1:]) % 256])
    assert list(packets(frame)) == [(5, 20, 0, 1., -2., 3.)]
    expect_error(lambda: list(packets(frame[:-1])))
    expect_error(lambda: list(packets(frame[:-1] + bytes([frame[-1] ^ 1]))))
    expect_error(lambda: list(streams('unknown')))

    # Test exact bin boundaries, 16-bit counter wrap, RMS, target and timing.
    p = np.arange(81*4 + 1)
    c = (65532+5*p) % 65536
    ts = 381493+250*p
    status = p*0
    w = np.zeros((len(ts), 3))
    w[:, 0] = np.deg2rad(p//4)
    w[:, 2] = np.deg2rad(3*(-1.)**p)
    a, _ = windows(c, ts, status, w)
    np.testing.assert_array_equal(a['ix'], [19, 69])
    np.testing.assert_allclose(a['g'][0, :, 0], np.arange(29))
    np.testing.assert_allclose(a['g'][0, :, 2], 0, atol=1.e-7)
    np.testing.assert_allclose(a['y'][1, 21:], np.sqrt(np.arange(71, 81)**2 + 9))
    np.testing.assert_allclose(a['t'][0], np.arange(31)*.1 + .075)
    # No future rate can change the first 20 input blocks.
    w2 = w.copy()
    w2[80:] *= 2
    b, _ = windows(c, ts, status, w2)
    np.testing.assert_array_equal(a['g'][0, :20], b['g'][0, :20])
    assert b['y'][0, 21] != a['y'][0, 21]
    expect_error(lambda: windows(c, ts+(p >= 100)*1000, status, w))
    expect_error(lambda: windows(c+1*(p == 113), ts, status, w))
    for bit in (11, 12, 13):
        expect_error(lambda: windows(c, ts, status | (1 << bit), w))
    w[0, 0] = np.nan
    expect_error(lambda: windows(c, ts, status, w))
    print('XBus, bins, timing, RMS, causal history, fault injection OK')


def audit(g):
    # Check all ten possible input histories per task. No labels used.
    from training.source17 import follow
    from training.replay17 import OLD, NEW, cases
    from training.eval14 import check

    def fingerprints(arr):
        x = np.array(arr, dtype='<f4', order='C', copy=True)
        x[x == 0.] = 0.
        assert x.shape[1:] == (20, 3)
        for row in x:
            yield row.tobytes()

    novel = set()
    for j in range(10):
        novel.update(fingerprints(g[:, j:j+20, :]))
    assert len(novel) == len(g)*10
    counts = Counter()

    def compare(group, arr):
        counts[group] += len(arr)
        if not novel.isdisjoint(fingerprints(arr)):
            raise ValueError('overlap with '+group)

    # Scan the full stored series, including rows discarded during fitting.
    def entire(part, x):
        compare(part, np.lib.stride_tricks.sliding_window_view(x, 20, axis=0).swapaxes(1, 2))

    for i in range(4):
        with np.load(ROOT/f'data/gyro{i}.npz', allow_pickle=False) as z:
            entire('Pohang', z['gyro'])
    for i in range(6, 12):
        with np.load(ROOT/f'data/cal12-{i}.npz', allow_pickle=False) as z:
            entire('DMIAN', z['h'][:, :15].reshape(-1, 5, 3).mean(1))
    for part in ('fit', 'dev'):
        for _, _, x, _ in follow(part):
            entire('CANOE', x)
    for group in (*OLD, *NEW):
        for _, ix, x, y, t in cases(group):
            check(ix, x, y, t)
            for j in range(10):
                compare(group, x[:, j:j+20])
    print(json.dumps(dict(novel=len(novel), scanned=dict(counts), total=sum(counts.values()),
                          matched=0), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', action='store_true')
    args = parser.parse_args()
    validate_cases()
    (key, ix, g, y, t), = streams()
    assert y.shape == t.shape == (1106, 10) and np.all(t[:, 0] == 0)
    print(key, len(ix), 'verified')
    if args.prior:
        from training.eval14 import check
        check(ix, g, y, t)
        audit(g)
