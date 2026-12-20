"""Yapay sınıf dizileriyle matematik ve rapor biçimi denetimi."""

from importlib.util import find_spec
import json
import unittest

from training.sessions import LABELS


HAS_SKLEARN = find_spec("sklearn") is not None
if HAS_SKLEARN:
    import numpy as np

    from training.metrics import classification_metrics


@unittest.skipUnless(HAS_SKLEARN, "Metrik testleri eğitim ortamında scikit-learn gerektirir.")
class ClassificationMetricsTests(unittest.TestCase):
    def test_imbalanced_counts_and_asymmetric_confusion_matrix(self):
        actual = [0, 0, 0, 1, 1, 2, 3, 4]
        predicted = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32)
        result = classification_metrics(actual, predicted)
        self.assertEqual(result["confusion_matrix"], [
            [2, 1, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 1, 0],
        ])
        self.assertEqual(list(result["support"].values()), [3, 2, 1, 1, 1])
        self.assertEqual(tuple(result["support"]), LABELS)
        self.assertEqual(tuple(result["per_class_f1"]), LABELS)
        expected = {
            "valid_record": 4 / 5,
            "missing_record": 1 / 2,
            "duplicate_record": 2 / 3,
            "invalid_format": 2 / 3,
            "timestamp_inconsistent": 0,
        }
        for name, f1 in expected.items():
            self.assertAlmostEqual(result["per_class_f1"][name], f1)
        self.assertAlmostEqual(result["accuracy"], 5 / 8)
        self.assertAlmostEqual(result["macro_precision"], 1 / 2)
        self.assertAlmostEqual(result["macro_recall"], 19 / 30)
        self.assertAlmostEqual(result["macro_f1"], 79 / 150)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_absent_classes_stay_in_both_axes_and_macro_denominator(self):
        result = classification_metrics([4], [4])
        self.assertEqual(result["accuracy"], 1.0)
        for metric in ("macro_precision", "macro_recall", "macro_f1"):
            self.assertEqual(result[metric], 1 / 5)
        self.assertEqual(list(result["support"].values()), [0, 0, 0, 0, 1])
        self.assertEqual(result["confusion_matrix"][4], [0, 0, 0, 0, 1])
        self.assertEqual(result["confusion_matrix"][:4], [[0] * 5] * 4)

    def test_empty_or_unequal_lengths_are_rejected(self):
        for actual, predicted in (([], []), ([1], []), ([0], [0, 1])):
            with self.subTest(actual=actual, predicted=predicted), self.assertRaises(ValueError):
                classification_metrics(actual, predicted)

    def test_invalid_class_ids_are_rejected_on_both_sides(self):
        for value in (-1, 5, True, 1.0, "1", None, [1], np.bool_(False)):
            for actual, predicted in (([value], [0]), ([0], [value])):
                with self.subTest(actual=actual, predicted=predicted), self.assertRaises(ValueError):
                    classification_metrics(actual, predicted)
