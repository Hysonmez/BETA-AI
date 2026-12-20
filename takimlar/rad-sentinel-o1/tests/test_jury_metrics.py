"""Bağımsız, bellekte oluşturulmuş sınıf dizileriyle jüri metriklerini doğrular."""

from importlib.util import find_spec
import json
from random import Random
import unittest

from src.application.metrics import classification_metrics


class JuryMetricsTests(unittest.TestCase):
    def test_hand_calculated_scores_follow_supplied_class_order(self):
        labels = ("son", "ilk", "orta")
        actual = iter([0, 0, 0, 1, 1, 2, 2, 2, 2])
        predicted = iter([0, 0, 1, 0, 1, 1, 1, 2, 1])
        scores = classification_metrics(actual, predicted, labels=labels)
        self.assertEqual(scores["confusion_matrix"], [[2, 1, 0], [1, 1, 0], [0, 3, 1]])
        self.assertEqual(scores["support"], {"son": 3, "ilk": 2, "orta": 4})
        for key, expected in (
            ("per_class_precision", [2 / 3, 1 / 5, 1]),
            ("per_class_recall", [2 / 3, 1 / 2, 1 / 4]),
            ("per_class_f1", [2 / 3, 2 / 7, 2 / 5]),
        ):
            self.assertEqual(tuple(scores[key]), labels)
            self.assertEqual(list(scores[key].values()), expected)
        self.assertAlmostEqual(scores["accuracy"], 4 / 9)
        self.assertAlmostEqual(scores["macro_precision"], 28 / 45)
        self.assertAlmostEqual(scores["macro_recall"], 17 / 36)
        self.assertAlmostEqual(scores["macro_f1"], 142 / 315)
        self.assertEqual(json.loads(json.dumps(scores, allow_nan=False)), scores)

    def test_unpredicted_unobserved_and_absent_classes_are_counted(self):
        labels = ("a", "b", "c", "d")
        result = classification_metrics([0, 0, 2], [1, 1, 2], labels=labels)
        for metric in ("precision", "recall", "f1"):
            self.assertEqual(result["per_class_" + metric], {"a": 0, "b": 0, "c": 1, "d": 0})
            self.assertEqual(result["macro_" + metric], 1 / 4)
        self.assertEqual(result["support"], {"a": 2, "b": 0, "c": 1, "d": 0})
        self.assertEqual(len(result["confusion_matrix"]), 4)
        self.assertEqual(result["confusion_matrix"][3], [0, 0, 0, 0])

    def test_empty_or_unequal_inputs_are_rejected(self):
        for actual, predicted in (([], []), ([0, 1], [0]), ([0], [0, 1])):
            with self.subTest(actual=actual, predicted=predicted), self.assertRaises(ValueError):
                classification_metrics(actual, predicted, labels=("a", "b"))

    def test_class_ids_cannot_coerce_or_escape_the_label_range(self):
        for value in (-1, 2, True, 1.0, float("nan"), float("inf"), "1", None, [0]):
            for actual, predicted in (([value], [0]), ([0], [value])):
                with self.subTest(actual=actual, predicted=predicted), self.assertRaises(ValueError):
                    classification_metrics(actual, predicted, labels=("a", "b"))

    def test_invalid_class_names_are_rejected(self):
        for labels in ((), ("a", "a"), ("",), ("  ",), (0, "b"), "ab"):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                classification_metrics([0], [0], labels=labels)

    def test_training_wrapper_retains_previous_report_fields(self):
        from training.metrics import classification_metrics as training_metrics
        from training.sessions import LABELS

        actual, predicted = [0, 1, 3, 4], [1, 1, 3, 2]
        scores = classification_metrics(actual, predicted, labels=LABELS)
        keys = ("accuracy", "macro_f1", "macro_precision", "macro_recall",
                "per_class_f1", "confusion_matrix", "support")
        self.assertEqual(training_metrics(actual, predicted), {key: scores[key] for key in keys})

    @unittest.skipUnless(find_spec("sklearn"), "İsteğe bağlı scikit-learn karşılaştırması.")
    def test_reference_agreement_on_seeded_labels(self):
        import numpy as np
        from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

        rng = Random(120515)
        labels = ("a", "b", "c", "d", "e")
        ids = tuple(range(len(labels)))
        actual = np.array(rng.choices(ids[:4], k=37), dtype=np.int64)
        predicted = np.array(rng.choices(ids[1:], k=37), dtype=np.int32)
        result = classification_metrics(actual, predicted, labels=labels)
        precision, recall, f1, support = precision_recall_fscore_support(
            actual, predicted, labels=ids, zero_division=0
        )
        for key, values in (("precision", precision), ("recall", recall), ("f1", f1)):
            self.assertAlmostEqual(result["macro_" + key], values.mean())
            for name, value in zip(labels, values, strict=True):
                self.assertAlmostEqual(result["per_class_" + key][name], value)
        self.assertEqual(list(result["support"].values()), support.tolist())
        self.assertEqual(result["accuracy"], accuracy_score(actual, predicted))
        matrix = confusion_matrix(actual, predicted, labels=ids)
        self.assertEqual(result["confusion_matrix"], matrix.tolist())
