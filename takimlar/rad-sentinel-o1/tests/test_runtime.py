"""Akış komutlarını gerçek yerel CPU modeli ve geçici sentetik dosyalarla sınar."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from runtime.cli import main
from runtime.config import RuntimeConfig
from simulation.engine import EnvironmentalSensorSimulator, Fault
from simulation.files import open_writer


HAS_RUNTIME = find_spec("numpy") is not None and find_spec("onnxruntime") is not None
if HAS_RUNTIME:
    from src.infrastructure.inference import onnx_engine


def run_cli(*args, code=0):
    with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
        status = main([*args, "--format", "jsonl"])
    if status != code:
        raise AssertionError((status, err.getvalue(), out.getvalue()))

    def parse(stream):
        return [json.loads(line, parse_constant=reject) for line in stream.getvalue().splitlines()]

    def reject(token):
        raise AssertionError(token)

    return parse(out), parse(err)


class ConfigTests(unittest.TestCase):
    def test_invalid_config_stops_before_session(self):
        with patch("runtime.cli.load_engine") as create:
            for args in (("--window-size", "5"), ("--stride", "0"), ("--count", "-1"),
                         ("--interval", "NaN"), ("--interval", "inf"), ("--interval", "0")):
                rows, errors = run_cli("simulate", *args, code=1)
                self.assertEqual(rows, [])
                self.assertEqual(errors[0]["stage"], "configuration")
            create.assert_not_called()
        for bad in ({"stride": True}, {"max_records": 1.5}, {"window_size": 6.0}):
            with self.assertRaises(ValueError):
                RuntimeConfig(**bad)

    def test_missing_runtime_is_a_structured_error(self):
        with patch.dict("sys.modules", {"onnxruntime": None}):
            rows, errors = run_cli("health", code=1)
        self.assertFalse(rows)
        self.assertEqual(errors[0]["stage"], "model_load")
        self.assertIn("onnxruntime", errors[0]["message"])


@unittest.skipUnless(HAS_RUNTIME, "Çıkarım testleri NumPy ve ONNX Runtime gerektirir.")
class RuntimeTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_one_session_for_many_windows_and_metadata_order(self):
        with patch.object(onnx_engine, "cpu_session", wraps=onnx_engine.cpu_session) as create:
            rows, errors = run_cli("simulate", "--seed", "13", "--count", "60")
        create.assert_called_once()
        self.assertFalse(errors)
        self.assertEqual(len(rows), 55)
        config = RuntimeConfig()
        metadata = json.loads(config.metadata_path.read_text(encoding="utf-8"))
        for i, row in enumerate(rows, 6):
            self.assertEqual(row["window_end_record"], i)
            self.assertEqual(row["data_origin"], "synthetic")
            self.assertEqual(row["execution_provider"], config.execution_provider)
            self.assertEqual(row["model_version"], metadata["model_version"])
            self.assertEqual(row["preprocessing_version"], metadata["preprocessing_version"])
            self.assertEqual(row["predicted_class"], metadata["class_labels"][row["class_id"]])
            self.assertEqual(list(row["class_scores"]), metadata["class_labels"])
            self.assertEqual(row["confidence"], max(row["class_scores"].values()))
            self.assertAlmostEqual(sum(row["class_scores"].values()), 1)
            self.assertGreaterEqual(row["end_to_end_latency_ms"], row["inference_latency_ms"])

    def test_config_relative_paths_cli_override_and_logging(self):
        config = self.folder / "settings.json"
        config.write_text(json.dumps({
            "model_path": "../../model/rad_sentinel.onnx",
            "metadata_path": "../../model/metadata.json",
            "preprocessing_path": "../../configs/preprocessing.json",
            "execution_provider": "CPUExecutionProvider", "window_size": 6,
            "max_records": 11, "interval": 0.5, "stride": 4,
            "output_format": "console", "log_level": "INFO",
        }), encoding="utf-8")
        rows, logs = run_cli("simulate", "--config", str(config), "--stride", "2")
        self.assertEqual([row["window_end_record"] for row in rows], [6, 8, 10])
        self.assertEqual(rows[0]["window_end_timestamp"], "2026-01-01T00:00:02.500000+00:00")
        self.assertEqual(logs[0]["records_processed"], 11)
        self.assertEqual(logs[0]["successful_inferences"], 3)
        config.write_text('{"unknown":42}', encoding="utf-8")
        rows, errors = run_cli("info", "--config", str(config), code=1)
        self.assertFalse(rows)
        self.assertEqual(errors[0]["stage"], "configuration")

    def test_once_short_stream_and_ctrl_c(self):
        rows, errors = run_cli("simulate", "--once")
        self.assertFalse(errors)
        self.assertEqual([r["window_end_record"] for r in rows], [6])
        rows, logs = run_cli("simulate", "--count", "5")
        self.assertFalse(rows)
        self.assertEqual(logs[0]["windows_created"], 0)
        with patch("runtime.cli.write_prediction", side_effect=KeyboardInterrupt):
            rows, logs = run_cli("simulate", "--continuous", code=130)
        self.assertFalse(rows)
        self.assertEqual(logs, [{"status": "stopped", "stage": "simulate"}])

    def test_replay_is_deterministic_and_matches_existing_engine(self):
        sim = EnvironmentalSensorSimulator(seed=113)
        rows = [s for row in sim.generate(11)
                for s in sim.apply_fault(row, Fault.DUPLICATE if row.sequence == 4 else None)]
        engine = onnx_engine.OnnxEngine()
        expected = [
            engine.predict_logits(engine.prepare(rows[i:i+6]))[0].tolist()
            for i in range(len(rows) - 5)
        ]
        for suffix in ("csv", "json"):
            path = self.folder / f"simulated.{suffix}"
            with open_writer(path) as write:
                for sample in rows:
                    write(sample)
            original = path.read_bytes()
            for _ in range(2):
                results, errors = run_cli("replay", "--input", str(path))
                self.assertFalse(errors)
                self.assertEqual([r["logits"] for r in results], expected)
                self.assertTrue(all(r["data_origin"] == "synthetic" for r in results))
                self.assertTrue(all(r["source_id"].startswith(suffix + ":") for r in results))
            self.assertEqual(path.read_bytes(), original)

    def test_broken_replay_after_a_valid_window_reports_error_only_on_stderr(self):
        path = self.folder / "stream.csv"
        with open_writer(path) as write:
            for sample in EnvironmentalSensorSimulator(7).generate(6):
                write(sample)
        with path.open("a", encoding="utf-8") as file:
            file.write("bad,row\n")
        results, errors = run_cli("replay", "--input", str(path), code=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["processing_status"], "ok")
        self.assertEqual(errors[0]["status"], "error")
        self.assertEqual(errors[0]["stage"], "source")
        self.assertEqual(errors[0]["stats"]["failed_operations"], 1)
        self.assertEqual(errors[0]["stats"]["successful_inferences"], 1)

    def test_benchmark_excludes_warmup_and_reuses_session(self):
        with patch.object(onnx_engine, "cpu_session", wraps=onnx_engine.cpu_session) as create:
            rows, errors = run_cli("benchmark", "--count", "22", "--warmup", "3", "--stride", "2")
        self.assertFalse(errors)
        create.assert_called_once()
        report, = rows
        self.assertEqual(report["warmup_calls_excluded"], 3)
        self.assertEqual(report["records_processed"], 22)
        self.assertEqual(report["windows_created"], 9)
        self.assertEqual(report["successful_inferences"], 9)
        self.assertEqual(report["failed_operations"], 0)
        self.assertAlmostEqual(report["windows_per_second"] * report["total_seconds"], 9)
        for metric in ("inference_latency_ms", "preprocessing_latency_ms", "end_to_end_latency_ms"):
            timing = report[metric]
            self.assertGreaterEqual(timing["p99"], timing["p95"])
            self.assertGreaterEqual(timing["p95"], timing["median"])
            self.assertGreaterEqual(timing["mean"], 0)
