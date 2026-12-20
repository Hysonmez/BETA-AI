from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tespit_isiharitasi import paint_detection_heat


class DetectionHeatTest(unittest.TestCase):
    def test_overlay_is_local_transparent_and_keeps_image_type(self):
        original = np.full((100, 140, 3), 120, dtype=np.uint8)
        image = original.copy()
        paint_detection_heat(image, (20, 20, 100, 80), .9)
        self.assertEqual(image.dtype, np.uint8)
        np.testing.assert_array_equal(image[:20], original[:20])
        np.testing.assert_array_equal(image[80:], original[80:])
        np.testing.assert_array_equal(image[:, :20], original[:, :20])
        np.testing.assert_array_equal(image[:, 100:], original[:, 100:])
        self.assertTrue(np.any(image[40:60, 40:80] != original[40:60, 40:80]))
        self.assertLess(int(np.max(np.abs(image.astype(int) - 120))), 90)

    def test_score_controls_opacity(self):
        low = np.full((64, 64, 3), 120, np.uint8)
        high = low.copy()
        paint_detection_heat(low, (0, 0, 64, 64), .3)
        paint_detection_heat(high, (0, 0, 64, 64), .95)
        low_change = np.abs(low.astype(int) - 120).sum()
        high_change = np.abs(high.astype(int) - 120).sum()
        self.assertGreater(high_change, low_change)

    def test_invalid_zero_and_offscreen_boxes_do_not_change_frame(self):
        for box, score in [((0, 0, 20, 20), 0), ((5, 5, 5, 5), .9),
                           ((-20, -20, -1, -1), .9), ((100, 100, 120, 120), .9),
                           ((0, 0, float('nan'), 20), .9), ((0, 0, 20, 20), float('inf'))]:
            image = np.full((64, 64, 3), 120, np.uint8)
            before = image.copy()
            paint_detection_heat(image, box, score)
            np.testing.assert_array_equal(image, before)

    def test_partially_visible_box_is_clipped(self):
        image = np.full((64, 64, 3), 120, np.uint8)
        paint_detection_heat(image, (-10, -10, 30, 30), .9)
        self.assertTrue(np.any(image[:30, :30] != 120))
        self.assertTrue(np.all(image[30:, :] == 120))
        self.assertTrue(np.all(image[:, 30:] == 120))


if __name__ == '__main__':
    unittest.main()
