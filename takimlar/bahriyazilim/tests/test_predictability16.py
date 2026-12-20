"""Sensitivity checks on synthetic inputs and on the five declared H2OmniX journeys."""
import csv
import unittest

import numpy as np

from training.build_predictability16 import align, clock_windows
from training.predictability16 import (OUT, TRIPS, GRU, Candidate, Stop, checked_inputs, comparisons,
                                       combine_phase, midrank, order_stats, origins, replay, run_length)


class SensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.series = checked_inputs(OUT)

    def test_sensor_pairing_tie_and_out_of_bounds(self):
        primary = {'center': np.array([0., 1., 2., 3.])}
        secondary = {'center': np.array([-.05, .05, .96, 1.98, 3.11]),
                     'speed': np.array([1., 2., 3., 4., 5.])}
        values, skew = align(primary, secondary)
        np.testing.assert_array_equal(values, [2., 3., 4., -1.])
        np.testing.assert_allclose(skew, [50., -40., -20., 110.])

    def test_clock_window_right_boundary_and_past_only(self):
        t = np.arange(30)*.01
        # Block 1 ends at 0.2. Its 0.1 boundary must be excluded.
        t[10:20] += .01
        t[20:] += .02
        t[10] = .1
        t[19] = .2
        w = np.zeros((30, 3))
        w[19, 1] = 3.
        w[10, 0] = 200.
        w[20:] = 1000.
        count, rms = clock_windows(t, w)
        self.assertEqual(count[0], 0)
        self.assertEqual(count[1], 9)
        self.assertAlmostEqual(rms[1], 1.)

    def test_fixed_and_incomplete_origins(self):
        t = np.arange(131)*.1
        np.testing.assert_array_equal(origins(t, 0)[0], [19, 69, 119])
        np.testing.assert_array_equal(origins(t, 1)[0], [20, 70])
        t[3:] += .1
        clean, rejected = origins(t, 0)
        np.testing.assert_array_equal(clean, [69, 119])
        self.assertEqual(rejected, 1)
        with self.assertRaises(ValueError):
            origins(t, 50)

    def test_all_fifty_phases_partition_starts(self):
        for d in self.series.values():
            sets = [origins(d['end'], p) for p in range(50)]
            starts = np.concatenate([ix for ix, _ in sets])
            self.assertEqual(len(set(starts)), len(starts))
            self.assertEqual(len(starts) + sum(n for _, n in sets), len(d['end'])-30)

    def test_dip_continues_beyond_window(self):
        v = np.array([True, True, True, False, True, False, True])
        self.assertEqual(run_length(v, 2), 3)
        self.assertEqual(run_length(v, 3), 0)
        self.assertEqual(run_length(v, 4), 1)
        self.assertEqual(run_length(v, 6), 1)

    def test_rank_direction_ties_and_constant(self):
        y = np.array([[.2, .2, .8, .9], [1., 3., 2., 4.], [2., 2., 2., 2.]])
        np.testing.assert_array_equal(midrank(y)[0], [1.5, 1.5, 3., 4.])
        v = y.copy()
        v[1] *= -1.
        result = order_stats(y, v)
        np.testing.assert_allclose(result['rho'][:2], [1., -1.])
        self.assertTrue(np.isnan(result['rho'][2]))
        self.assertEqual(result['actual_rank_at_forecast_min'][1], 4.)

    def test_unrevealed_samples_do_not_affect_decision(self):
        d = self.series[2]
        for app in (GRU(Candidate()), Stop()):
            before, heads = replay(app, d['speed'], d['g'], [19])
            g = d['g'].copy()
            g[20+int(before[0, 0]):] = -80.
            after, others = replay(app, d['speed']+30., g, [19])
            np.testing.assert_array_equal(before, after)
            for k in heads:
                np.testing.assert_array_equal(heads[k], others[k])

    def test_initial_phase_is_identical_and_paired(self):
        methods = {'gru': GRU(Candidate()), 'stop': Stop()}
        with np.load(OUT.parent/'choices.npz', allow_pickle=False) as frozen:
            parts = [comparisons(methods, self.series[i], i, 0, frozen) for i in TRIPS]
        scores, _, events, _ = combine_phase(parts, 0)
        self.assertEqual(len(events), 21)
        self.assertEqual([x['selected_ok'] for x in scores], [4, 10])
        self.assertEqual([x['selected_confirmed'] for x in scores], [4, 9])
        self.assertEqual([x['approved'] for x in scores], [0, 0])
        self.assertEqual([x['possible'] for x in scores], [20, 20])

    def test_repeated_offsets_are_not_independent_targets(self):
        with (OUT/'approvals.csv').open() as f:
            offers = list(csv.DictReader(f))
        stop = [row for row in offers if row['method'] == 'stop']
        self.assertEqual(len(stop), 8)
        self.assertEqual({(r['trip'], r['target']) for r in stop}, {('2', '102')})
        self.assertTrue(all(r['wrong'] == '1' for r in stop))
