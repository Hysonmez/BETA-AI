"""Öğrenimsiz kurallar, eğitim ayrımı ve PC ölçümünün denetimleri."""

from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from simulation.engine import EnvironmentalSensorSimulator
from src.application.preprocessing import Preprocessor
from training.dataset import build_dataset
from training.preprocessing import CONFIG, fit_training
from training.sessions import LABELS, SPLITS
from training.storage import ROOT, load_split, read_index, split_path


HAS_SKLEARN = find_spec("sklearn") is not None
if HAS_SKLEARN:
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    from training.baselines.evaluate import ARTIFACTS, RESULTS, load_inputs, run_comparison, save_results
    from training.baselines.random_forest import build_random_forest
    from training.baselines.rule_based import RuleBasedBaseline
    from training.benchmark import benchmark_predict
    from training.metrics import classification_metrics


@unittest.skipUnless(HAS_SKLEARN, "Karşılaştırma testleri eğitim ortamında çalışır.")
class RuleTests(unittest.TestCase):
    def setUp(self):
        self.processor = Preprocessor.load(ROOT / CONFIG)
        self.rows = tuple(EnvironmentalSensorSimulator(seed=19).generate(7))
        self.rule = RuleBasedBaseline()

    def test_rules_need_only_numeric_observations_and_no_fit(self):
        a, b, c, d, e, f, g = self.rows
        windows = [
            (a, b, c, d, e, f),
            (a, b, d, e, f, g),
            (a, b, b, c, d, e),
            (a, b, replace(c, temperature_c="invalid"), d, e, f),
            (a, b, replace(c, timestamp=a.timestamp), d, e, f),
        ]
        inputs = np.asarray([self.processor.prepare(w) for w in windows]).reshape(5, 66)
        before = inputs.copy()
        self.assertFalse(hasattr(self.rule, "fit"))
        self.assertEqual([LABELS[i] for i in self.rule.predict(inputs)], [
            "valid_record", "missing_record", "duplicate_record",
            "invalid_format", "timestamp_inconsistent",
        ])
        np.testing.assert_array_equal(inputs, before)

    def test_false_duplicate_and_combined_fault_are_rejected(self):
        a, b, c, d, e, f, g = self.rows
        for records in (
            (a, b, replace(b, pressure_hpa=b.pressure_hpa + 1), c, d, e),
            (a, b, d, replace(e, temperature_c="invalid"), f, g),
        ):
            matrix = self.processor.prepare(records)
            with self.assertRaises(ValueError):
                self.rule.predict(np.asarray(matrix).reshape(1, 66))

    def test_rule_checks_width_type_and_finiteness(self):
        with self.assertRaises(ValueError):
            self.rule.predict(np.zeros((6, 11)))
        with self.assertRaises(TypeError):
            self.rule.predict(np.zeros((1, 66), dtype=bool))
        with self.assertRaises(ValueError):
            self.rule.predict(np.full((1, 66), np.nan))

    def test_benchmark_counts_unique_examples_once_and_excludes_warmup(self):
        sample = np.asarray(self.processor.prepare(self.rows[:6])).reshape(1, 66)
        inputs = np.repeat(sample, 2, axis=0)
        ticks = [10, 1010, 2000, 5000, 6000, 9000, 10000, 11000]
        with patch("training.benchmark.perf_counter_ns", side_effect=ticks):
            predictions, times = benchmark_predict(self.rule, inputs, warmup=2, repeats=2)
        self.assertEqual(predictions.tolist(), [0, 0])
        self.assertEqual(times["timed_calls"], 4)
        self.assertEqual(times["mean_us"], 2.0)
        self.assertEqual(times["median_us"], 2.0)
        self.assertEqual(times["p95_us"], 3.0)


@unittest.skipUnless(HAS_SKLEARN, "Eğitim bağımlılıkları gerekli.")
class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        small = patch.dict(SPLITS, train=1, validation=1, test=1)
        small.start()
        self.addCleanup(small.stop)
        build_dataset(self.root, seed=53)
        self.processor = fit_training(self.root)
        path = self.root / CONFIG
        path.parent.mkdir()
        path.write_text(json.dumps(self.processor.to_dict()), encoding="utf-8")

    def test_inputs_match_existing_preprocessing_without_metadata(self):
        x, y = load_inputs(self.root, "train", self.processor)
        self.assertEqual(x.shape, (50, 66))
        self.assertEqual(x.dtype, np.float64)
        expected = {
            (tuple(v for row in matrix for v in row), label)
            for matrix, label in load_split("train", self.root, preprocessor=self.processor)
        }
        self.assertEqual({(tuple(row), target) for row, target in zip(x, y)}, expected)

    def test_forbidden_split_rejected_before_file_access(self):
        with patch("training.integrity.split_path") as locate:
            with self.assertRaises(ValueError):
                load_inputs(self.root, "test", self.processor)
            locate.assert_not_called()

    def test_copied_training_data_and_changed_labels_stop_comparison(self):
        train = split_path(self.root, "train")
        val = split_path(self.root, "validation")
        sample = train / "ornekler" / next(iter(read_index(train)))
        destination = val / "ornekler" / next(iter(read_index(val)))
        destination.write_bytes(sample.read_bytes())
        with self.assertRaisesRegex(ValueError, "doğrulama oturumuyla"):
            load_inputs(self.root, "validation", self.processor)
        labels = train / "etiketler.csv"
        lines = labels.read_text(encoding="utf-8").splitlines()
        name, label = lines[1].split(",")
        lines[1] = f"{name},{(int(label) + 1) % len(LABELS)}"
        labels.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hedefi hatalı"):
            run_comparison(self.root)

    def test_seeded_forest_is_reproducible(self):
        x, y = load_inputs(self.root, "train", self.processor)
        first = build_random_forest().fit(x, y)
        second = build_random_forest().fit(x, y)
        self.assertEqual(first.random_state, 42)
        self.assertEqual(first.n_jobs, 1)
        np.testing.assert_array_equal(first.predict_proba(x), second.predict_proba(x))

    def test_changed_training_coefficient_blocks_fit(self):
        config = self.processor.to_dict()
        config["transformations"]["zscore"]["temperature_c"]["mean"] += 1.0
        (self.root / CONFIG).write_text(json.dumps(config), encoding="utf-8")
        with patch.object(LogisticRegression, "fit") as fit:
            with self.assertRaisesRegex(ValueError, "katsayıları"):
                run_comparison(self.root)
            fit.assert_not_called()

    def test_real_fit_calls_only_receive_training_and_metrics_only_count_validation(self):
        expected_x, expected_y = load_inputs(self.root, "train", self.processor)
        with (
            patch.object(LogisticRegression, "fit", autospec=True,
                         side_effect=LogisticRegression.fit) as lr,
            patch.object(RandomForestClassifier, "fit", autospec=True,
                         side_effect=RandomForestClassifier.fit) as rf,
            patch("training.integrity.split_path", wraps=split_path) as locate,
        ):
            report, artifacts = run_comparison(self.root)
        for fit in (lr, rf):
            fit.assert_called_once()
            _, x, y = fit.call_args.args
            np.testing.assert_array_equal(x, expected_x)
            np.testing.assert_array_equal(y, expected_y)
        self.assertEqual({c.args[1] for c in locate.call_args_list}, {"train", "validation"})
        save_results(self.root, report, artifacts)
        self.assertEqual(json.loads((self.root / RESULTS).read_text(encoding="utf-8")), report)
        self.assertEqual(set(artifacts), {"logistic_regression", "random_forest"})
        self.assertFalse(report["test_evaluated"])
        self.assertEqual(report["evaluation"]["split"], "validation")
        self.assertEqual(report["input_width"], 66)
        val_x, val_y = load_inputs(self.root, "validation", self.processor)
        for name, entry in report["models"].items():
            matrix = entry["metrics"]["confusion_matrix"]
            self.assertEqual([sum(row) for row in matrix], [10] * 5)
            self.assertEqual(entry["inference"]["timed_calls"], 150)
            if name == "rule_based":
                restored = RuleBasedBaseline()
                self.assertIsNone(entry["training_time_ms"])
                self.assertIsNone(entry["model_size_bytes"])
            else:
                path = self.root / ARTIFACTS / f"{name}.pkl"
                self.assertEqual(entry["model_size_bytes"], path.stat().st_size)
                self.assertGreater(entry["training_time_ms"], 0.0)
                # Yalnızca bu testin kendi geçici dizininde ürettiği nesne.
                restored = pickle.loads(path.read_bytes())
            self.assertEqual(entry["metrics"], classification_metrics(val_y, restored.predict(val_x)))
