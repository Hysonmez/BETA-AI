"""MITO timing ablation. No raw cache, network, card or accelerator required."""
import hashlib
import json
import unittest

import numpy as np

from src.predict09 import Candidate
from training.build_mito16 import (OUT, PAD, GROUPS, STAGES, bins, body_rate, integrate, recover,
                                   validate_ticks)
from training.eval14 import datasets
from training.mito16 import replay, score


class ChainTests(unittest.TestCase):
    def test_rotation_round_trip_and_yaw_wrap(self):
        gyro = np.random.default_rng(1616).normal(0., 25., (3, 312, 3))
        gyro[0, :, :] = (0., 0., 135.)
        deg = integrate(gyro)
        self.assertTrue((np.diff(deg[0, :, 0]) < -300).any())
        for a, v in zip(deg, gyro):
            np.testing.assert_allclose(body_rate(a, np.full(len(v), .01)), v, atol=1e-9, rtol=0)

    def test_constant_rotation_straddles_first_sample(self):
        ticks = np.arange(-1, 311, 2)
        g = np.zeros((1, 310+PAD, 3))
        g[:, :, 0] = -3.
        mean, y = recover(integrate(g)[0], ticks, True)
        np.testing.assert_allclose(mean, np.tile([-3., 0., 0.], (29, 1)), atol=1e-7)
        np.testing.assert_allclose(y, 3., atol=1e-7)

    def test_right_closed_boundaries_and_bad_clocks(self):
        ticks = np.arange(0, 311, 2)
        edges, n = validate_ticks(ticks)
        np.testing.assert_array_equal(n, np.full(31, 5))
        self.assertEqual((edges[4], edges[5], edges[-1]), (0, 1, 30))
        for bad in (ticks[1:], ticks[:-10], np.array([]), np.arange(-3, 311, 2),
                    np.arange(0, 311, 5), np.array([0, 0, 2])):
            with self.assertRaises(ValueError):
                validate_ticks(bad)

    def test_gyro_after_boundary_cannot_change_completed_blocks(self):
        gyro = np.random.default_rng(66).normal(0., 8., (1, 310+PAD, 3))
        ticks = np.array([b+j for b in range(0, 310, 10) for j in (0, 2, 5, 7)]+[310])
        old = recover(integrate(gyro)[0], ticks, True)
        # Replace the final 0.8 s after 23 completed bins. Only two targets are already known.
        gyro[:, PAD+230:] *= 40.
        new = recover(integrate(gyro)[0], ticks, True)
        np.testing.assert_array_equal(old[0][:23], new[0][:23])
        np.testing.assert_array_equal(old[1][:2], new[1][:2])
        self.assertGreater(float(abs(old[1][2:]-new[1][2:]).max()), 5.)

    def test_duration_weighted_rates(self):
        ticks = np.array([b+j for b in range(0, 310, 10) for j in (0, 2, 5, 7)]+[310])
        # Alternating zero velocity (20 ms) / +10 deg/s yaw (30 ms).
        angles = np.zeros((len(ticks), 3))
        angles[:, 0] = np.cumsum(np.r_[0, (np.diff(ticks)==3)*.3])
        g1, y1 = bins(angles, ticks, weighted=False)
        g2, y2 = bins(angles, ticks, weighted=True)
        np.testing.assert_allclose(g1[:, 2], 5.)
        np.testing.assert_allclose(g2[:, 2], 6.)
        np.testing.assert_allclose(y1, np.sqrt(50.))
        np.testing.assert_allclose(y2, np.sqrt(60.))

    def test_current_request_does_not_see_its_targets(self):
        model = Candidate()
        _, ix, g, y, _ = next(datasets('fresh'))
        a = replay(model, ix[:1], g[:1], y[:1])
        replacement = g[:1].copy()
        replacement[:, int(a[0, 0])+20:] = -150.
        b = replay(model, ix[:1], replacement, np.full_like(y[:1], 250.))
        np.testing.assert_array_equal(a, b)

    def test_wrong_and_late_are_counted_once(self):
        paths = np.array([[1., 1., 1., 1.2], [0., 0., 1.8, 2.1], [0., 0., 1.1, 1.7],
                          [0., 1., 1.2, 1.5]])
        y = np.array([[1., 2.], [1., 1.], [1., 1.], [1.5, 1.]])
        t = np.tile([0., .91], (4, 1))
        row = score(paths, y, paths, t, y, np.ones((4, 29, 3)))
        self.assertEqual(row['correct'], 1)
        self.assertEqual(row['both'], 1)
        self.assertEqual(row['missed_time_or_motion'], 1)
        self.assertEqual(row['high_prediction'], 1)
        self.assertEqual(row['blocked_margin'], 1)

    def test_all_schedules_present_and_aligned(self):
        meta = json.loads((OUT/'audit.json').read_text())
        self.assertEqual(hashlib.sha256((OUT/'chains.npz').read_bytes()).hexdigest(),
                         meta['chained_inputs_sha256'])
        with np.load(OUT/'chains.npz', allow_pickle=False) as z:
            for group in GROUPS:
                used = {s: set() for s in STAGES}
                for key, ix, g, y, _ in datasets(group):
                    prefix = f'{group}_{key}_'
                    np.testing.assert_array_equal(ix, z[prefix+'ix'])
                    np.testing.assert_array_equal(z[prefix+'clock_schedule'], z[prefix+'rounded_schedule'])
                    for stage in STAGES:
                        name = prefix+stage+'_'
                        self.assertEqual(z[name+'g'].shape, g.shape)
                        self.assertEqual(z[name+'y'].shape, y.shape)
                        self.assertTrue(np.isfinite(z[name+'g']).all())
                        self.assertTrue(np.isfinite(z[name+'y']).all())
                        used[stage].update(map(int, z[name+'schedule']))
                for ids in used.values():
                    if group == 'fresh':
                        self.assertEqual(ids, set(range(535)))
                    else:
                        self.assertEqual(len(ids), 173)
