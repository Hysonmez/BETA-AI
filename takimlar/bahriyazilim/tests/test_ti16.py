"""Checks independent of proprietary accelerators, Docker or network."""
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from training.prepare_ti16 import input_set, prefix
from training.probe16 import validate_inputs, summarize_y


class TestTI16(unittest.TestCase):
    def setUp(self):
        self.dev = np.random.default_rng(16).normal(size=(128, 16, 4, 10)).astype('f')

    def test_layout(self):
        x = input_set(self.dev)
        validate_inputs(x)
        self.assertEqual(x.shape, (743, 16, 4, 10))
        for j in (0, 151, 495, 639):
            self.assertEqual(x[j+1].ravel()[j], 8)
        x[19, 2, 3, 1] += 1
        with self.assertRaises(ValueError):
            validate_inputs(x)

    def test_bad_scale(self):
        x = input_set(self.dev)
        x[642] = 0
        with self.assertRaises(ValueError):
            validate_inputs(x)
        x[12, 0, 0, 0] = float('nan')
        with self.assertRaises(ValueError):
            validate_inputs(x)

    def test_output_sensitivity(self):
        x = input_set(self.dev).reshape(743, 640)
        summary = summarize_y(x)
        self.assertEqual(summary['pulse_responses'], 640)
        self.assertEqual(summary['distinct_dev'], 32)
        self.assertEqual(summary['scales_distinct'], [7]*10)
        const = summarize_y(np.ones((743, 30)))
        self.assertEqual(const['pulse_responses'], 0)
        self.assertEqual(const['distinct_dev'], 1)
        with self.assertRaises(ValueError):
            summarize_y(x[:-1])

    @unittest.skipUnless(find_spec('onnx') is not None, 'ONNX export dependency required')
    def test_identity_prefix_equivalence(self):
        import onnx
        import onnxruntime as ort
        m = onnx.load(Path(__file__).resolve().parents[1] / 'model/wave14.onnx')
        orig = m.SerializeToString()
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
        for stop in (2, 4, 6, 8, 9):
            a, b = [ort.InferenceSession(prefix(m, stop, identity=keep).SerializeToString(), cfg,
                                         providers=['CPUExecutionProvider']) for keep in (True, False)]
            for row in self.dev[:4]:
                ref, act = [s.run(None, {'x': row[None]})[0] for s in (a,b)]
                np.testing.assert_allclose(ref, act, atol=1.e-6, rtol=1.e-6)
            self.assertEqual(orig, m.SerializeToString())
