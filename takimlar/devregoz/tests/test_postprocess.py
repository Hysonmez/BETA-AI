import unittest

import numpy as np

from devregoz import postprocess as pp


def ti(dets, labels):
    return {"dets": np.asarray(dets, np.float32), "labels": np.asarray(labels, np.int64)}


class TiDetsLabelsTest(unittest.TestCase):
    def test_two_named_outputs_with_batch_axis(self):
        out = ti([[[10, 10, 50, 50, 0.9], [0, 0, 5, 5, 0.2]]], [[3, 1]])
        r = pp.parse_ti_dets_labels(out, 0.1, 6, 640, 200)
        self.assertEqual(r.dets.shape, (2, 6))
        self.assertEqual(r.dets[0].tolist(), [10, 10, 50, 50, np.float32(0.9), 3])

    def test_empty_output_is_0x6(self):
        r = pp.parse_ti_dets_labels(ti(np.zeros((0, 5)), np.zeros((0,))), 0.01, 6, 640, 200)
        self.assertEqual(r.dets.shape, (0, 6))

    def test_length_mismatch_and_columns(self):
        with self.assertRaises(pp.OutputError):
            pp.parse_ti_dets_labels(ti([[0, 0, 1, 1, 0.5]], [1, 2]), 0.1, 6, 640, 200)
        with self.assertRaises(pp.OutputError):
            pp.parse_ti_dets_labels(ti([[0, 0, 1, 1]], [1]), 0.1, 6, 640, 200)
        with self.assertRaises(pp.OutputError):
            pp.parse_ti_dets_labels({"dets": np.zeros((2, 1, 5))}, 0.1, 6, 640, 200)

    def test_padding_rows_below_threshold_are_dropped(self):
        r = pp.parse_ti_dets_labels(ti([[1, 1, 9, 9, 0.8], [0, 0, 0, 0, 0.0], [0, 0, 0, 0, -1]], [2, 0, 0]),
                                    0.01, 6, 640, 200)
        self.assertEqual(r.dets.shape[0], 1)

    def test_invalid_rows_raise(self):
        for dets, labels in (([[1, 1, 9, 9, np.nan]], [1]), ([[1, 1, np.inf, 9, 0.5]], [1]),
                             ([[1, 1, 9, 9, 0.5]], [6]), ([[1, 1, 9, 9, 1.5]], [1])):
            with self.assertRaises(pp.OutputError):
                pp.parse_ti_dets_labels(ti(dets, labels), 0.01, 6, 640, 200)

    def test_fractional_label_raises(self):
        out = {"dets": np.array([[1, 1, 9, 9, 0.5]], np.float32), "labels": np.array([0.5], np.float32)}
        with self.assertRaises(pp.OutputError):
            pp.parse_ti_dets_labels(out, 0.01, 6, 640, 200)

    def test_clip_drop_zero_area_sort_and_limit(self):
        out = ti([[-5, -5, 20, 20, 0.3], [700, 700, 800, 800, 0.9], [1, 1, 2, 2, 0.5], [3, 3, 4, 4, 0.5]],
                 [0, 1, 2, 3])
        r = pp.parse_ti_dets_labels(out, 0.01, 6, 640, 2)
        self.assertEqual(r.dropped_zero_area, 1)
        self.assertEqual(r.dets[:, 5].tolist(), [2, 3])  # stable order on equal score, limit 2
        r = pp.parse_ti_dets_labels(out, 0.01, 6, 640, 200)
        self.assertEqual(r.dets[-1, :4].tolist(), [0, 0, 20, 20])

    def test_one_part_keeps_only_its_best_label(self):
        rows = np.array([[11, 10, 51, 50, 0.9, 6], [40, 10, 80, 50, 0.7, 1], [10, 10, 50, 50, 0.6, 1]], float)
        self.assertEqual(pp.one_label_per_part(rows, 0.45)[:, 4:].tolist(), [[0.9, 6], [0.7, 1]])  # neighbour stays
        self.assertEqual(pp.one_label_per_part(pp.EMPTY, 0.45).shape, (0, 6))


if __name__ == "__main__":
    unittest.main()
