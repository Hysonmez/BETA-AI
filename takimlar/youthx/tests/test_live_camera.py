from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

from youthx.camera import Camera, HEADER, SIZE, PREVIEW_SIZE
from youthx.inspection import WhiteBalance
from youthx.references import Photo, ReferenceModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from edge_alarm import features


class LiveCameraTests(unittest.TestCase):
    def test_live_and_recording_payloads(self):
        for live, preview in ((True, False), (False, True), (False, False)):
            with self.subTest(live=live, preview=preview):
                camera = Camera(Path("camera"), "test", (0, 0, 1920, 1080),
                                live=live, preview=preview)
                raw = b"" if live else bytes(SIZE)
                color = bytes([37]) * PREVIEW_SIZE if live or preview else b""
                payload = raw + color
                self.assertEqual(camera.payload_size, len(payload))
                camera._read = Mock(side_effect=[HEADER.pack(4000000000, 14, len(payload)), payload])
                frame = camera.read(1)
                self.assertEqual((frame.captured_s, frame.sequence), (4, 14))
                self.assertEqual(frame.raw, raw)
                self.assertEqual(frame.preview, color)
                if live:
                    self.assertEqual(camera.command[-1], "--live")
                    with self.assertRaises(ValueError):
                        frame.gray()

    def test_color_mapping_preserves_bayer_values(self):
        samples = np.random.default_rng(13).integers(384, 3400, (180, 320, 3), dtype=np.uint16)
        balance = WhiteBalance()
        result = balance.render(samples)
        np.testing.assert_array_equal(result, balance.table[samples, np.arange(3)])

    def test_edge_feature_order_matches_training(self):
        image = np.random.default_rng(42).integers(0, 255, (164, 160, 3), dtype=np.uint8)
        rgb = image.astype(np.float32).reshape(82, 2, 80, 2, 3).mean((1, 3))
        rgb = (rgb + 8) / (rgb.mean((0, 1)) + 8)
        r, g, b = rgb.transpose(2, 0, 1)
        channels = np.stack([rgb.mean(-1), r - g, b - g], -1)
        expected = []
        for n in (1, 3, 8):
            h, w = 82 // n, 80 // n
            block = channels[:h*n, :w*n].reshape(h, n, w, n, 3).mean((1, 3))
            mean = block.mean((0, 1))
            expected.extend([mean - block.min((0, 1)), block.max((0, 1)) - mean, block.std((0, 1))])
            for axis in (0, 1):
                diff = np.abs(np.diff(block, axis=axis))
                expected.extend([diff.max((0, 1)), diff.mean((0, 1))])
        np.testing.assert_allclose(features(image), np.log(np.concatenate(expected) + .003), atol=2e-4)

    def test_exposure_retry_keeps_background_veto(self):
        rng = np.random.default_rng(20)
        cloth = rng.integers(117, 124, (164, 160, 1), dtype=np.uint8).repeat(3, axis=2)
        background = rng.integers(118, 123, (164, 160, 1), dtype=np.uint8).repeat(3, axis=2)
        model = ReferenceModel(Photo(p, label, str(i)) for i in range(3)
                               for p, label in [(cloth, "fabric"), (background, "background")])
        self.assertEqual(model.target(cloth + 45), "fabric")
        self.assertNotEqual(model.target(background + 45), "fabric")
        self.assertNotEqual(model.target(background + 80), "fabric")
