"""Structural checks. Exercise arithmetic only on synthetic arrays. Never run predictors."""
import unittest
import numpy as np

from training.extra16 import KEY, datasets, prepare, validate


class ExternalTrialTests(unittest.TestCase):
    def test_identity_and_shapes(self):
        (key, ix, g, y, t), = datasets()
        self.assertEqual(key, KEY)
        self.assertEqual(g.shape, (1910, 29, 3))
        self.assertEqual(y.shape, (1910, 10))
        self.assertEqual(t.shape, (1910, 10))
        np.testing.assert_array_equal(ix, np.arange(1910)*50+19)
        np.testing.assert_allclose(t, np.tile(np.arange(10)*.1, (1910, 1)), atol=1e-12, rtol=0)

    def test_synthetic_units_and_endpoints(self):
        x = np.zeros((324, 3))
        x[84:88, 0] = np.deg2rad([0., 0., 6., -6.])
        x[120:124, 1] = np.pi
        x[200:204, 2] = np.pi/2
        z = prepare(x)
        validate(z)
        np.testing.assert_array_equal(z['ix'], [19, 69])
        self.assertAlmostEqual(float(z['y'][0, 21]), np.sqrt(18.), places=6)
        self.assertEqual(z['g'][0, 21, 0], 0.)
        self.assertEqual(z['y'][0, -1], 180.)
        self.assertEqual(z['g'][1, 0, 2], 90.)
        self.assertEqual(len(prepare(x[:-1])['ix']), 1)

    def test_future_not_in_initial_history(self):
        x = np.zeros((124, 3))
        early = prepare(x)
        x[80:] = 17.
        changed = prepare(x)
        np.testing.assert_array_equal(early['g'][0, :20], changed['g'][0, :20])
        self.assertFalse(np.array_equal(early['g'][0, 20:], changed['g'][0, 20:]))

    def test_input_error_is_not_silently_filtered(self):
        for x in (np.zeros((123, 3)), np.zeros((124, 4)), np.full((124, 3), np.nan)):
            with self.assertRaises(ValueError):
                prepare(x)
        z = prepare(np.zeros((124, 3)))
        z['t'][0, 4] = 7.
        with self.assertRaises(ValueError):
            validate(z)
