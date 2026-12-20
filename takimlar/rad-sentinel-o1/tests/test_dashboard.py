"""Panelin gerçek CPU sonuçlarını ve yalnızca geçici sentetik akışları sınar."""

from dataclasses import asdict
from http.client import HTTPConnection
from importlib.util import find_spec
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from runtime.config import RuntimeConfig
from runtime.runner import load_engine, run_stream
from simulation.engine import EnvironmentalSensorSimulator
from simulation.files import open_writer
from src.infrastructure.sources import SyntheticStreamSource


HAS_RUNTIME = find_spec("numpy") is not None and find_spec("onnxruntime") is not None
if HAS_RUNTIME:
    from dashboard.state import DashboardState


@unittest.skipUnless(HAS_RUNTIME, "Panel testleri NumPy ve ONNX Runtime gerektirir.")
class DashboardStateTests(unittest.TestCase):
    def setUp(self):
        self.config = RuntimeConfig(execution_provider="cpu", max_records=8)
        self.engine = load_engine(self.config)
        self.state = DashboardState(self.engine)
        self.addCleanup(self.state.close)

    def finish(self, expected="completed"):
        deadline = monotonic() + 5
        while monotonic() < deadline:
            snap = self.state.view("snapshot")
            if snap["status"]["state"] != "running":
                self.assertEqual(snap["status"]["state"], expected, snap["status"])
                json.dumps(snap, allow_nan=False)
                return snap
            sleep(0.01)
        self.fail("Panel akışı zamanında tamamlanmadı.")

    def test_idle_has_no_fabricated_samples_or_timings(self):
        snap = self.state.view("snapshot")
        self.assertEqual(snap["status"]["state"], "idle")
        self.assertIsNone(snap["latest"]["sample"])
        self.assertIsNone(snap["latest"]["prediction"])
        for key in ("last_ms", "mean_ms", "p95_ms", "end_to_end_ms"):
            self.assertIsNone(snap["status"]["performance"][key])

    def test_predictions_match_existing_cpu_runtime(self):
        reference = []
        source = SyntheticStreamSource(seed=42, interval=0.05)
        stats = run_stream(self.engine, source, self.config, reference.append, Event())
        self.state.start({"seed": 42, "interval": 0.05, "count": 8})
        snap = self.finish()
        self.assertEqual(snap["status"]["model"]["execution_provider"], "CPUExecutionProvider")
        self.assertEqual(snap["status"]["stats"], asdict(stats))
        self.assertEqual(snap["status"]["source_id"], source.source_id)
        for event, result in zip(snap["events"], reference, strict=True):
            self.assertEqual(event["data_origin"], "synthetic")
            for key in ("source_id", "window_end_timestamp", "predicted_class", "class_scores"):
                self.assertEqual(event[key], getattr(result, key))
        latency = [row["inference_latency_ms"] for row in snap["events"]]
        metrics = snap["status"]["performance"]
        self.assertEqual(metrics["last_ms"], latency[-1])
        self.assertAlmostEqual(metrics["mean_ms"], sum(latency) / len(latency))
        self.assertTrue(min(latency) <= metrics["p95_ms"] <= max(latency))

    def test_invalid_temperature_is_retained_without_inventing_a_prediction(self):
        self.state.start({"seed": 1, "count": 3, "interval": 0.05, "fault": "wrong_type", "fault_at": 3})
        snap = self.finish()
        self.assertEqual(snap["latest"]["sample"]["temperature_c"], "invalid")
        self.assertIsNone(snap["latest"]["prediction"])
        self.assertEqual(snap["events"], [])

    def test_missing_sample_is_not_replaced_or_renumbered(self):
        self.state.start({"count": 6, "interval": 0.05, "fault": "missing", "fault_at": 3})
        rows = self.finish()["history"]
        self.assertEqual([r["sequence"] for r in rows[:4]], [1, 2, 4, 5])
        self.assertTrue(all(r["data_origin"] == "synthetic" for r in rows))

    def test_bounded_history_keeps_latest_and_session_totals(self):
        self.state.start({"seed": 9, "count": 130, "interval": 0.05}, warmup=130)
        snap = self.finish()
        self.assertEqual([r["sequence"] for r in snap["history"]], list(range(11, 131)))
        self.assertEqual([r["window_end_record"] for r in snap["events"]], list(range(81, 131)))
        self.assertEqual(snap["status"]["stats"]["successful_inferences"], 125)

    def test_stop_is_idempotent_and_restart_clears_the_previous_window(self):
        self.state.start({"count": 100, "interval": 10}, warmup=6)
        with self.assertRaises(RuntimeError):
            self.state.start({})
        self.state.stop()
        self.state.stop()
        self.finish("stopped")
        self.state.start({"count": 1, "seed": 13})
        snap = self.finish()
        self.assertEqual(len(snap["history"]), 1)
        self.assertEqual(snap["events"], [])

    def test_csv_and_json_replay_preserve_observations(self):
        samples = list(EnvironmentalSensorSimulator(seed=71, interval=2).generate(6))
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            for fmt in ("csv", "json"):
                path = Path(tmp) / f"demo.{fmt}"
                with open_writer(path) as write:
                    for sample in samples:
                        write(sample)
                self.state.start({"format": fmt, "content": path.read_text(encoding="utf-8"),
                                  "interval": 0.05, "count": 8})
                snap = self.finish()
                self.assertEqual(snap["history"], [asdict(sample) for sample in samples])
                prediction = snap["latest"]["prediction"]
                self.assertEqual(prediction["source_id"], snap["status"]["source_id"])
                self.assertEqual(prediction["window_end_timestamp"], samples[-1].timestamp)

    def test_inference_failure_does_not_publish_a_result(self):
        with patch.object(self.engine, "predict_prepared", side_effect=RuntimeError("Deneme")):
            self.state.start({"count": 6, "interval": 0.05})
            snap = self.finish("error")
        self.assertEqual(snap["status"]["stats"]["failed_operations"], 1)
        self.assertEqual(snap["events"], [])

    def test_invalid_start_options_do_not_start_a_stream(self):
        for options in ({"count": True}, {"count": 100001}, {"interval": 0.01},
                        {"interval": 61}, {"seed": "42"}, {"path": "demo.csv"},
                        {"fault": "unknown", "fault_at": 3}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.state.start(options)
        self.assertEqual(self.state.view("snapshot")["status"]["state"], "idle")

    def test_replay_rejects_non_synthetic_origin_and_keeps_prior_observations(self):
        rows = [asdict(s) for s in EnvironmentalSensorSimulator(5).generate(2)]
        rows[1]["data_origin"] = "physical"
        self.state.start({"format": "json", "content": json.dumps(rows), "interval": 0.05})
        snap = self.finish("error")
        self.assertEqual(snap["history"], rows[:1])
        self.assertEqual(snap["status"]["stats"]["failed_operations"], 1)
        self.assertNotIn("content", snap["status"]["settings"])
        self.assertFalse(snap["events"])

    def test_duplicate_and_timestamp_faults_keep_original_order(self):
        for fault in ("duplicate", "timestamp"):
            self.state.start({"count": 7, "fault": fault, "fault_at": 4}, warmup=7)
            snap = self.finish()
            if fault == "duplicate":
                self.assertEqual(snap["history"][3], snap["history"][4])
                self.assertEqual(len(snap["history"]), 8)
            else:
                self.assertLess(snap["history"][3]["timestamp"], snap["history"][2]["timestamp"])

    def test_cli_serves_real_cpu_results_locally_then_closes_worker(self):
        from dashboard import __main__ as cli

        create = cli.create_server
        ready = Event()
        services, results = [], []

        def capture(state, host, port):
            server = create(state, host, port)
            services.append((server, state))
            ready.set()
            return server

        original = socket.socket.connect

        def local_only(sock, address):
            self.assertEqual(address[0], "127.0.0.1")
            return original(sock, address)

        with patch.object(cli, "create_server", capture), patch.object(socket.socket, "connect", local_only):
            worker = Thread(target=lambda: results.append(cli.main(["--provider", "cpu", "--port", "0"])))
            worker.start()
            self.assertTrue(ready.wait(5))
            server, state = services[0]
            try:
                deadline = monotonic() + 4
                while state.view("latest")["prediction"] is None and monotonic() < deadline:
                    sleep(0.01)
                for path in ("/", "/app.js", "/styles.css", "/charts.js", "/api/health", "/api/snapshot"):
                    client = HTTPConnection(*server.server_address, timeout=3)
                    try:
                        client.request("GET", path)
                        response = client.getresponse()
                        self.assertEqual(response.status, 200)
                        data = response.read()
                        if path == "/api/snapshot":
                            self.assertEqual(json.loads(data)["latest"]["prediction"]["data_origin"], "synthetic")
                        elif path == "/api/health":
                            self.assertEqual(json.loads(data)["status"], "ok")
                        else:
                            self.assertTrue(data)
                    finally:
                        client.close()
            finally:
                server.shutdown()
                worker.join(4)
            self.assertEqual(results, [0])
            self.assertEqual(state.view("status")["state"], "stopped")
            with self.assertRaises(RuntimeError):
                state.start({})

    @patch("platform.machine", return_value="x86_64")
    def test_device_mode_rejects_a_pc(self, _machine):
        with self.assertRaises(RuntimeError):
            DashboardState(self.engine, mode="device")
