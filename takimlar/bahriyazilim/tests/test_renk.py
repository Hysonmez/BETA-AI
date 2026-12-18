import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from aqua import Detector
from renk import is_cast


class CastRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = Detector('cpu')
        y, x = np.indices((192, 160))
        cls.d = y-96-.061*(x-80)

    def shade(self, channels):
        step = .5+.5*np.tanh(self.d/3.)
        a = 180-step[:, :, None]*np.array(channels)
        a -= 28*np.exp(-.5*(self.d/1.2)**2)[:, :, None]
        return np.rint(a).astype('uint8')

    def test_warm_cold_cast(self):
        for channels in ([22, 30, 40], [40, 30, 22]):
            a = self.shade(channels)
            self.assertIsNone(self.net.measure(a, 16)[0])
            z = np.zeros((192, 10))
            z[np.rint(96+.061*(np.arange(10)*16-72)).astype(int), np.arange(10)] = 5
            self.assertTrue(is_cast(a, z, 96))

    def test_real_edge_geometry(self):
        for glint in (0, 36):
            a = 175-(self.d >= 0)[:, :, None]*np.array([44., 28., 14.])
            a += glint*np.exp(-.5*((self.d+1)/1.3)**2)[:, :, None]
            a = np.rint(a).astype('uint8')
            self.assertAlmostEqual(self.net.measure(a, 16)[0], 8, delta=.5)

    def test_no_wraparound_or_minority_veto(self):
        a = self.shade([28, 38, 40])
        z = np.zeros((192, 10))
        z[96, :4] = 5
        for row in (6, 96, 185):
            self.assertFalse(is_cast(a, z, row))

    def test_resized_one_inference(self):
        a = self.shade([40, 34, 24])
        b = a.repeat(2, 0).repeat(2, 1)
        before = self.net.calls
        self.assertIsNone(self.net.measure(b, 16)[0])
        self.assertEqual(self.net.calls, before+1)
        np.testing.assert_array_equal(a, b[::2, ::2])

    def test_invalid_logits(self):
        _, context = self.net.prepare(self.shade([40, 34, 24]))
        with self.assertRaises(ValueError):
            self.net.decode(np.full((192, 10), np.nan), context)
