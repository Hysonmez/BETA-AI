"""Pencere sınırları ve eğitim girdisiyle aynı gözlem sırası."""

import unittest

from simulation.engine import EnvironmentalSensorSimulator, Fault
from src.application.features import WINDOW_SIZE, extract_features
from src.application.window import SlidingWindow
from src.domain import DataOrigin


class SlidingWindowTests(unittest.TestCase):
    def setUp(self):
        self.sim = EnvironmentalSensorSimulator(seed=17)

    def test_buffer_is_bounded_and_windows_are_snapshots(self):
        builder = SlidingWindow(origin=DataOrigin.SIMULATED)
        first = None
        for i, row in enumerate(self.sim.generate(5000), 1):
            window = builder.push(row)
            self.assertEqual(len(builder), min(i, WINDOW_SIZE))
            if i < WINDOW_SIZE:
                self.assertIsNone(window)
            else:
                first = first or window
                self.assertEqual(window.observations[0].sequence, i - WINDOW_SIZE + 1)
                self.assertIs(window.observations[-1], row)
        self.assertEqual(first.observations, tuple(self.sim.generate(6)))

    def test_stride_counts_received_rows_even_when_larger_than_window(self):
        for stride in (1, 2, 6, 8):
            builder = SlidingWindow(stride=stride, origin=DataOrigin.SIMULATED)
            ends = [r.sequence for r in self.sim.generate(26) if builder.push(r)]
            self.assertEqual(ends, list(range(6, 27, stride)))
        for stride in (0, -1, 0.5, True):
            with self.assertRaises(ValueError):
                SlidingWindow(stride=stride, origin=DataOrigin.SIMULATED)

    def test_preserves_gaps_duplicates_temperature_mask_and_signed_time(self):
        builder = SlidingWindow(origin=DataOrigin.SIMULATED)
        a, _, c, d, e, f = self.sim.generate(6)
        rows = (a, c, c, *self.sim.apply_fault(d, Fault.WRONG_TYPE),
                *self.sim.apply_fault(e, Fault.TIMESTAMP), f)
        for row in rows:
            window = builder.push(row)
        self.assertEqual(window.observations, rows)
        self.assertIs(window.observations[1], window.observations[2])
        features = extract_features(window.observations)
        self.assertEqual([r[1] for r in features], [0, 2, 0, 1, 1, 1])
        self.assertEqual(features[3][3], 0.0)
        self.assertLess(features[4][2], 0.0)
