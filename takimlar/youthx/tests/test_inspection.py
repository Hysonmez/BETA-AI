import unittest

import numpy as np

from youthx.inspection import WhiteBalance, locate_defects


class PreviewInspectionTests(unittest.TestCase):
    def test_fabric_edges_are_excluded_and_two_marks_are_localized(self):
        scene = np.full((180, 320, 3), 175, dtype=np.uint8)
        scene[:, :44] = 25
        scene[:, 286:] = 33
        scene[18:61, 130:142] = 65
        scene[97:124, 216:244] = 253

        boxes, (left, right) = locate_defects(scene)

        self.assertGreaterEqual(left, 44)
        self.assertLessEqual(right, 286)
        self.assertEqual(len(boxes), 2)
        for box, mark in zip(boxes, ((130, 18, 142, 61), (216, 97, 244, 124))):
            bounds = (box.left, box.top, box.right, box.bottom)
            self.assertTrue(all(abs(found - expected) <= 3 for found, expected in zip(bounds, mark)))

    def test_white_balance_neutralizes_green_cast(self):
        raw = np.broadcast_to(np.array([600, 1100, 715], dtype=np.uint16), (180, 320, 3))

        pixel = WhiteBalance().render(raw)[0, 0]

        self.assertLessEqual(int(pixel.max()) - int(pixel.min()), 1)
