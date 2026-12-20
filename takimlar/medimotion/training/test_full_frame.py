import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tam_kare import infer_full_frame
from canli_yol import Model
from yolox_algilayici import nchw_float32


class FakeModel:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = 0

    def run(self, _, feed):
        self.calls += 1
        assert feed['images'].shape == (1, 3, 416, 416)
        return [np.asarray(next(self.outputs), dtype=np.float32).reshape(-1, 6)]


class FullFrameTest(unittest.TestCase):
    def test_pack_preserves_strided_pixels_and_independent_buffers(self):
        image = np.arange(13 * 17 * 3, dtype=np.uint8).reshape(13, 17, 3)
        view = image[::-1, ::-1, ::-1]
        packed = nchw_float32(view)
        self.assertEqual(packed.dtype, np.float32)
        self.assertTrue(packed.flags.c_contiguous)
        np.testing.assert_array_equal(packed, view.transpose(2, 0, 1)[None])
        second = nchw_float32(view)
        packed.fill(-1)
        np.testing.assert_array_equal(second, view.transpose(2, 0, 1)[None])
        np.testing.assert_array_equal(image.ravel(), np.arange(13 * 17 * 3, dtype=np.uint8))

    def test_float32_threshold_and_fractional_class_semantics(self):
        rows = [[10, 10, 20, 20, .7, 0],  # float32(.7) is below Python float .7
                [30, 30, 40, 40, .71, 2.9],
                [50, 50, 60, 60, .72, -.2],
                [1, 1, 5, 5, float('inf'), 1]]
        found = infer_full_frame(FakeModel([rows]), np.zeros((416, 416, 3), np.uint8),
                                 score_threshold=.7)
        self.assertEqual([row[5] for row in found], [0, 2])
        self.assertEqual([row[:4] for row in found], [[50., 50., 60., 60.], [30., 30., 40., 40.]])

    def test_live_tidl_time_includes_all_views(self):
        class Session:
            def run(self, *args):
                return [np.zeros((0, 6), np.float32)]

            def get_TI_benchmark_data(self):
                return {'ts:subgraph_0_proc_start': 1000000,
                        'ts:subgraph_0_proc_end': 3000000}

        model = Model.__new__(Model)
        model.session, model.name, model.frame_tidl_ms = Session(), 'images', 0.0
        model.run(None, {'images': np.zeros((1, 3, 416, 416), np.float32)})
        model.run(None, {'images': np.zeros((1, 3, 416, 416), np.float32)})
        self.assertEqual(model.last_tidl_ms, 2.0)
        self.assertEqual(model.frame_tidl_ms, 4.0)

    def test_inverse_coordinates_and_duplicate_merge(self):
        # The same 100,200–300,260 rectangle in a 1280×720 frame.
        first = [[32.5, 65, 97.5, 84.5, .9, 1]]
        second = [[32.5, 200*416/720, 97.5, 260*416/720, .8, 1]]
        model = FakeModel([first, second])
        rows = infer_full_frame(model, np.zeros((720, 1280, 3), np.uint8))
        self.assertEqual(model.calls, 2)
        self.assertEqual(len(rows), 1)
        np.testing.assert_allclose(rows[0][:4], [100, 200, 300, 260], atol=.001)

    def test_square_frame_needs_one_call(self):
        model = FakeModel([[[10, 10, 20, 20, .9, 1]]])
        infer_full_frame(model, np.zeros((416, 416, 3), np.uint8))
        self.assertEqual(model.calls, 1)

    def test_different_classes_and_invalid_padding(self):
        rows = [[10, 10, 50, 50, .9, 0], [10, 10, 50, 50, .8, 1],
                [500, 500, 600, 600, .99, 1], [0, 0, 20, 20, float('nan'), 1]]
        found = infer_full_frame(FakeModel([rows]), np.zeros((416, 416, 3), np.uint8))
        self.assertEqual([r[5] for r in found], [0, 1])


if __name__ == '__main__':
    unittest.main()
