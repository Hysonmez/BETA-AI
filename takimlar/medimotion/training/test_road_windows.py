"""Regression checks for road-window coverage and cross-class suppression."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from parcali_test import classwise_nms, detect, road_windows


class OversizedPrediction:
    def run(self, _, inputs):
        tensor = inputs['images']
        assert tensor.shape == (1, 3, 416, 416)
        assert tensor.dtype == np.float32
        return [np.array([[-20, -20, 500, 500, .9, 1]], dtype=np.float32)]


class RoadWindowsTest(unittest.TestCase):
    def test_covers_right_and_bottom_at_camera_resolutions(self):
        for w, h in ((640, 480), (1280, 720), (1920, 1080), (3840, 2160), (480, 640)):
            with self.subTest(size=(w, h)):
                windows = list(road_windows(w, h))
                self.assertTrue(windows)
                self.assertEqual(max(r[2] for r in windows), w)
                self.assertEqual(max(r[3] for r in windows), h)
                self.assertTrue(all(0 <= a < x <= w and 0 <= b < y <= h
                                    for a, b, x, y in windows))

    def test_overlapping_different_classes_survive(self):
        rows = [[10, 10, 100, 100, .95, 0],
                [10, 10, 100, 100, .90, 1],
                [11, 11, 101, 101, .70, 1]]
        self.assertEqual(classwise_nms(rows), rows[:2])

    def test_padding_predictions_are_clipped_to_image(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        rows, _ = detect(OversizedPrediction(), image)
        self.assertTrue(rows)
        self.assertTrue(all(0 <= a < x <= 1280 and 0 <= b < y <= 720
                            for a, b, x, y, _, _ in rows))

    def test_empty_input_has_clear_error(self):
        with self.assertRaises(ValueError):
            detect(OversizedPrediction(), np.zeros((0, 0, 3), np.uint8))


if __name__ == '__main__':
    unittest.main()
