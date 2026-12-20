"""CPU-only checks for trip separation, permutations, scoring and timing."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from training.doppler16 import (DEV, METHODS, PAIRS, TRIALS, decisions, fit_ids,
                                inner_for, labels, original_windows, summary)
from training.doppler16_report import interpolate, permutation_score, rows_from_trials
from training.nested13 import select


class NestedDoppler16(unittest.TestCase):
    def test_blocked_folds(self):
        for held in [(i,) for i in DEV] + list(PAIRS):
            ids = fit_ids(held)
            self.assertFalse(set(held) & set(ids))
            self.assertEqual(set(held) | set(ids), set(DEV))
            self.assertEqual(len(ids), 11-len(held))
        for invalid in [(), (2,2), (12,), (13,), (1,12), (1,2,3)]:
            with self.assertRaises(ValueError):
                fit_ids(invalid)
        with self.assertRaises(ValueError):
            original_windows(None, 12)

    def test_thresholds_never_use_outer_validation_score(self):
        for held in DEV:
            # Set the outer side to NaN so accidental reads cannot appear valid.
            table = {key: {i: (np.full(5, np.nan) if i == held
                               else np.array([-1., 0., .5, .4, .2])) for i in key}
                     for key in PAIRS}
            inner = inner_for(held, table)
            self.assertEqual(len(inner), 10)
            self.assertEqual(select(inner), 'gate0.05')
        self.assertEqual(select(np.zeros((10, 5))), 'slow')

    def test_labels_stay_in_their_windows_and_are_reproducible(self):
        d = SimpleNamespace(index=3, truth=np.arange(17), sizes=np.array([4,1,5,7]))
        y = labels(d, 3)
        np.testing.assert_array_equal(labels(d, 0), np.arange(17))
        np.testing.assert_array_equal(labels(d, 3), y)
        np.testing.assert_array_equal(d.truth, np.arange(17))
        self.assertFalse(np.array_equal(labels(d, 4), y))
        self.assertFalse(np.array_equal(d.truth, y))
        for j, n in zip(d.sizes.cumsum()-d.sizes, d.sizes):
            np.testing.assert_array_equal(np.sort(y[j:j+n]), d.truth[j:j+n])
        d.index = 12
        with self.assertRaises(ValueError):
            labels(d, 1)

    def test_predictions_do_not_take_truth_argument(self):
        d = SimpleNamespace(index=2, evaluation=np.zeros((3,24), dtype='f'),
                            ev_sizes=np.array([2,1]), slow=np.array([0,2]))
        pack = dict(train=[1,3], scale=np.ones(24))
        # Two packets, then one. Only the first window can switch.
        with patch('training.doppler16.predict', return_value=np.array([[.1, 0., -5.]])):
            idx = decisions(pack, d)
            self.assertEqual(idx.shape, (2, len(METHODS)+1))
            self.assertEqual(idx[0, METHODS.index('gate0.1')], 0)
            self.assertEqual(idx[0, METHODS.index('gate0.05')], 1)
            self.assertTrue((idx[1] == 2).all())
            pack['train'].append(2)
            with self.assertRaises(ValueError):
                decisions(pack, d)

    def test_score_denominator_and_positive_tail(self):
        s = summary(np.array([[2., 1., 1.], [1., 1., 1.]]))
        self.assertAlmostEqual(s['nested_gain'], 100./3.)
        self.assertEqual((s['wins'],s['losses']), (1,0))
        self.assertAlmostEqual(permutation_score(2., np.zeros(TRIALS))['plus_one_tail'],
                               1./(TRIALS+1))
        self.assertAlmostEqual(permutation_score(0., np.zeros(TRIALS))['plus_one_tail'], 1.)
        with self.assertRaises(ValueError):
            permutation_score(0., np.zeros(TRIALS-1))
        with self.assertRaises(ValueError):
            rows_from_trials([])

    def test_shift_changes_reference_not_packet(self):
        gt = np.array([[0.,0.,0.], [1.,0.,.1], [4.,0.,.4]])
        q = np.array([[-.1, .025, .05, .075, .2, .5]])
        values, valid = interpolate(gt, q)
        np.testing.assert_array_equal(valid, [[False, True, True, True, False, False]])
        np.testing.assert_allclose(values[0,1:4,0], [.25,.5,.75])


if __name__ == '__main__':
    unittest.main()
