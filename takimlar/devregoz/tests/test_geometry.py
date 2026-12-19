import unittest

import numpy as np

from devregoz import preprocess


class GeometryTest(unittest.TestCase):
    def test_camera_frame_crop(self):
        g = preprocess.geometry(1280, 720, 640)
        self.assertEqual((g.x0_px, g.y0_px, g.side_px), (280, 0, 720))
        self.assertAlmostEqual(g.scale, 640 / 720)

    def test_stored_square_frame_has_no_offset(self):
        g = preprocess.geometry(720, 720, 640)
        self.assertEqual((g.x0_px, g.y0_px), (0, 0))

    def test_round_trip_and_edges(self):
        g = preprocess.geometry(1280, 720, 640)
        boxes = np.array([[0, 0, 640, 640], [0, 0, 1, 1], [639, 639, 640, 640]], float)
        back = preprocess.boxes_to_model(preprocess.boxes_to_original(boxes, g), g)
        np.testing.assert_allclose(back, boxes, atol=1e-9)
        np.testing.assert_allclose(preprocess.boxes_to_original(boxes[:1], g), [[280, 0, 1000, 720]])

    def test_live_and_stored_paths_give_same_tensor(self):
        """U01/U04: 1280x720 live frame and its stored 720 crop give identical tensors."""
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        stored = frame[:, 280:1000].copy()
        a, _ = preprocess.prepare(frame, 640, "BGR", [0, 0, 0], [1, 1, 1], "float32")
        b, _ = preprocess.prepare(stored, 640, "BGR", [0, 0, 0], [1, 1, 1], "float32")
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (1, 3, 640, 640))
        self.assertEqual(a.dtype, np.float32)

    def test_color_and_normalisation(self):
        img = np.zeros((640, 640, 3), np.uint8)
        img[..., 0], img[..., 1], img[..., 2] = 10, 20, 30  # B, G, R
        bgr = preprocess.to_tensor(img, "BGR", [0, 0, 0], [1, 1, 1], "float32")
        rgb = preprocess.to_tensor(img, "RGB", [1, 2, 3], [0.5, 0.5, 0.5], "float32")
        self.assertEqual(bgr[0, :, 0, 0].tolist(), [10, 20, 30])
        self.assertEqual(rgb[0, :, 0, 0].tolist(), [14.5, 9.0, 3.5])

    def test_rejects_non_uint8_frame(self):
        with self.assertRaises(ValueError):
            preprocess.prepare(np.zeros((720, 720, 3), np.float32), 640, "BGR", [0, 0, 0], [1, 1, 1], "float32")


if __name__ == "__main__":
    unittest.main()
