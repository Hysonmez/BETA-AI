"""Bağımsız pencereler, zamanlama ve eksik değerlendirmede hata davranışı."""

from dataclasses import replace
from importlib.util import find_spec
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.infrastructure.quality_dataset import read_index, read_window
from .jury_fixture import ROOT, make_fixture


HAS_RUNTIME = find_spec("numpy") is not None and find_spec("onnxruntime") is not None
if HAS_RUNTIME:
    import numpy as np

    from evaluation.jury_evaluator import EvaluationError, evaluate
    from evaluation.reports import output_directory, publish
    from runtime.config import RuntimeConfig
    from runtime.runner import load_engine
    from src.infrastructure.inference import onnx_engine


@unittest.skipUnless(HAS_RUNTIME, "ONNX Runtime ve NumPy gerekli.")
class JuryEvaluatorTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / "samples"
        make_fixture(self.dataset, seed=91236000, repeats=2)

    def test_each_csv_creates_one_independent_window_on_one_session(self):
        with patch.object(onnx_engine, "cpu_session", wraps=onnx_engine.cpu_session) as session:
            engine = load_engine(RuntimeConfig())
            with patch.object(engine, "prepare", wraps=engine.prepare) as prepare:
                result = evaluate(self.dataset, engine)
            session.assert_called_once()
        targets = read_index(self.dataset, engine.class_labels)
        self.assertEqual(len(result.predictions), 10)
        self.assertEqual(prepare.call_count, len(targets))
        for name, call, row in zip(targets, prepare.call_args_list, result.predictions, strict=True):
            self.assertEqual(call.args, (read_window(self.dataset, name),))
            self.assertFalse(call.kwargs)
            self.assertEqual(row.filename, name)
            self.assertEqual(row.reference, targets[name])
        self.assertEqual(result.metrics["failed_samples"], 0)
        self.assertEqual(sum(map(sum, result.metrics["confusion_matrix"])), len(targets))

    def test_changed_targets_do_not_change_model_input_or_predictions(self):
        engine = load_engine(RuntimeConfig())
        original = evaluate(self.dataset, engine)
        targets = read_index(self.dataset, engine.class_labels)
        altered = ["dosya_adi,sinif_no"] + [
            f"{name},{(label + 1) % len(engine.class_labels)}" for name, label in targets.items()
        ]
        (self.dataset / "etiketler.csv").write_text("\n".join(altered) + "\n", encoding="utf-8")
        with patch.object(engine, "prepare", wraps=engine.prepare) as prepare:
            second = evaluate(self.dataset, engine)
        self.assertEqual([r.prediction for r in original.predictions],
                         [r.prediction for r in second.predictions])
        self.assertNotEqual(original.metrics["confusion_matrix"], second.metrics["confusion_matrix"])
        for name, call in zip(targets, prepare.call_args_list, strict=True):
            self.assertEqual(call.args[0], read_window(self.dataset, name))

    def test_controlled_clock_and_official_mapping(self):
        engine = load_engine(RuntimeConfig())
        result = evaluate(self.dataset, engine, clock_ns=count(0, 1_000_000).__next__)
        timing = result.performance
        self.assertEqual(timing["inference_ms"], dict(mean=1, median=1, p95=1, p99=1))
        self.assertEqual(timing["end_to_end_ms"]["median"], 3)
        self.assertAlmostEqual(timing["sample_loop_seconds"], 0.041)
        self.assertAlmostEqual(timing["evaluation_seconds"], 0.043)
        official = result.official_result()
        self.assertEqual(official["metrik_degeri"], result.metrics["macro_f1"])
        self.assertEqual(official["gecikme_ort_ms"], 1)
        self.assertEqual(official["gecikme_p95_ms"], 1)
        self.assertAlmostEqual(official["fps"], 10 / 0.041)

    def test_bad_tensor_and_inference_failure_are_counted_and_stop(self):
        engine = load_engine(RuntimeConfig())
        with patch.object(engine, "prepare", return_value=np.zeros((1, 65), dtype=np.float32)):
            with self.assertRaises(EvaluationError) as bad:
                evaluate(self.dataset, engine)
        self.assertIsInstance(bad.exception.__cause__, ValueError)
        self.assertEqual(bad.exception.counts["failed_samples"], 1)
        original = engine.predict_prepared
        calls = count()

        def fail_second(window, tensor):
            if next(calls) == 1:
                raise RuntimeError("çıkarım durdu")
            return original(window, tensor)

        with patch.object(engine, "predict_prepared", side_effect=fail_second):
            with self.assertRaises(EvaluationError) as failed:
                evaluate(self.dataset, engine)
        self.assertEqual(failed.exception.counts, {
            "total_samples": 10, "evaluated_samples": 1,
            "failed_samples": 1, "unprocessed_samples": 8,
        })

    def test_partial_reports_and_nonfinite_numbers_never_publish_success(self):
        engine = load_engine(RuntimeConfig())
        result = evaluate(self.dataset, engine)
        directory = output_directory(self.root / "results", self.dataset)
        for bad in (float("nan"), float("inf")):
            invalid = replace(result, metrics={**result.metrics, "macro_f1": bad})
            with self.assertRaises(ValueError):
                publish(directory, invalid, {})
            self.assertEqual(list(directory.iterdir()), [])
        original = Path.replace
        seen = []

        def interrupt(path, dest):
            self.assertFalse((directory / "sonuc.json").exists())
            seen.append(dest.name)
            if dest.name == "sonuc.json":
                raise OSError("yazma hatası")
            return original(path, dest)

        with patch.object(Path, "replace", interrupt), self.assertRaises(OSError):
            publish(directory, result, {})
        self.assertEqual(seen, ["predictions.csv", "evaluation_details.json", "sonuc.json"])
        self.assertFalse((directory / "sonuc.json").exists())
        self.assertFalse(list(directory.glob(".jury-*")))

    def test_cannot_write_inside_dataset_or_replace_an_old_result(self):
        forbidden = self.dataset / "out"
        with self.assertRaises(ValueError):
            output_directory(forbidden, self.dataset)
        self.assertFalse(forbidden.exists())
        saved = self.root / "sonuc.json"
        saved.write_bytes(b"preserve")
        with self.assertRaises(FileExistsError):
            output_directory(self.root, self.dataset)
        self.assertEqual(saved.read_bytes(), b"preserve")

    def test_concurrent_writer_cannot_mix_reports(self):
        result = evaluate(self.dataset, load_engine(RuntimeConfig()))
        directory = output_directory(self.root / "reports", self.dataset)
        lock = directory / ".jury-publish"
        lock.mkdir()
        with self.assertRaises(FileExistsError):
            publish(directory, result, {})
        self.assertEqual(list(directory.iterdir()), [lock])
