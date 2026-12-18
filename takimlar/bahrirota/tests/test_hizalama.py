"""Small CPU perturbation check on three previously examined synthetic frames."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'training')]
from gecis_kiyas import extra, TransitionCNN
from gecis import aligned, masked_logits, locate


class AlignmentTest(unittest.TestCase):
    def test_single_strip_peak_shift(self):
        net = TransitionCNN('cpu')
        for seed, label, idx, expected in (
            (71503823, 'golge', 25, -1),
            (732698501, 'bulanik', 77, 0),
            (71503823, 'bulanik', 22, 1),
        ):
            images = (im for group, im, _ in extra(seed) if group == label)
            frame = next(im for n, im in enumerate(images, 1) if n == idx)
            tensor, (mask, pixels) = net.prepare(frame)
            logits = masked_logits(net.infer(tensor), mask)
            row = locate(logits)[0]
            self.assertIsNotNone(row)
            self.assertEqual(aligned(pixels, logits, row), expected)
            # Hold the level fixed to isolate the local optical decision.
            for col in range(logits.shape[1]):
                for shift in (-1, 1):
                    with self.subTest(group=label, index=idx, strip=col, shift=shift):
                        changed = logits.copy()
                        changed[:, col] = np.roll(logits[:, col], shift)
                        changed[0 if shift == 1 else -1, col] = -1000.
                        self.assertEqual(aligned(pixels, changed, row), expected)
