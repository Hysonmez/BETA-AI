"""PC ve denetimli hata yolları. TIDL donanım testi içermez."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from runtime.cli import main
from runtime.config import RuntimeConfig
from runtime.runner import load_engine
from src.infrastructure.inference.contract import CPU_PROVIDER, ROOT, TIDL_PROVIDER
from src.infrastructure.inference.platform_info import detect_platform
from .jury_fixture import make_fixture, run_script


HAS_ORT = find_spec("numpy") is not None and find_spec("onnxruntime") is not None
if HAS_ORT:
    from src.infrastructure.inference import onnx_engine, tidl_engine


class DeviceTests(unittest.TestCase):
    @patch("platform.system", return_value="Linux")
    @patch("platform.machine", return_value="aarch64")
    def test_arm64_and_soc_alone_do_not_establish_board_identity(self, machine, system):
        with TemporaryDirectory(dir=ROOT / "tests") as temp:
            tree = Path(temp)
            self.assertFalse(detect_platform(tree)["is_o1"])
            (tree / "compatible").write_bytes(b"ti,j722s\x00")
            (tree / "model").write_bytes(b"T3 Gemstone O1 Obsidian\x00")
            self.assertFalse(detect_platform(tree)["is_o1"])
            (tree / "compatible").write_bytes(b"obsidian,am67a-t3-gem-o1\x00ti,j722s\x00")
            self.assertTrue(detect_platform(tree)["is_o1"])
            machine.return_value = "x86_64"
            self.assertFalse(detect_platform(tree)["is_o1"])
            machine.return_value = "aarch64"
            system.return_value = "Other"
            self.assertEqual(detect_platform(tree)["environment"], "unsupported")

    def test_config_aliases_precedence_and_relative_artifacts(self):
        self.assertEqual(RuntimeConfig().execution_provider, CPU_PROVIDER)
        with patch.dict(os.environ, {"RAD_SENTINEL_ARTIFACTS": "  "}):
            self.assertEqual(RuntimeConfig.load(None, {}).artifacts_path, RuntimeConfig().artifacts_path)
        with TemporaryDirectory(dir=ROOT / "tests") as temp, patch.dict(os.environ, {
            "RAD_SENTINEL_PROVIDER": "tidl", "RAD_SENTINEL_ARTIFACTS": "custom",
        }):
            env = RuntimeConfig.load(None, {})
            self.assertEqual(env.execution_provider, TIDL_PROVIDER)
            self.assertEqual(env.artifacts_path, ROOT / "custom")
            path = Path(temp) / "config.json"
            path.write_text('{"execution_provider":"cpu","artifacts_path":"files"}', encoding="utf-8")
            config = RuntimeConfig.load(path, {})
            self.assertEqual(config.execution_provider, CPU_PROVIDER)
            self.assertEqual(config.artifacts_path, path.parent / "files")
            override = RuntimeConfig.load(path, {"execution_provider": TIDL_PROVIDER})
            self.assertEqual(override.execution_provider, TIDL_PROVIDER)
        for invalid in ("", "auto", "TIDLCompilationProvider", "cuda", None):
            with self.assertRaises(ValueError):
                RuntimeConfig(execution_provider=invalid)


@unittest.skipUnless(HAS_ORT, "ONNX Runtime ve NumPy gerekli.")
class DeploymentTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)

    def test_cpu_factory_and_backward_compatible_health(self):
        engine = load_engine(RuntimeConfig(execution_provider="cpu"))
        self.assertEqual(engine.providers, (CPU_PROVIDER,))
        self.assertFalse(engine.experimental)
        for args in ([], ["--provider", "cpu"], ["--provider", CPU_PROVIDER]):
            with redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr:
                status = main(["health", "--format", "jsonl", *args])
            self.assertEqual(status, 0, stderr.getvalue())
            report = json.loads(stdout.getvalue())
            self.assertEqual(report["session_providers"], [CPU_PROVIDER])
            self.assertEqual(report["data_origin"], "synthetic")
            self.assertEqual(report["input_shape"], [1, 66])
            self.assertEqual(report["output_shape"], [1, 5])
            self.assertTrue(all(map(math.isfinite, report["logits"])))
            self.assertGreaterEqual(report["inference_latency_ms"], 0)

    def test_provider_missing_never_opens_cpu_session(self):
        with patch.object(tidl_engine.ort, "get_available_providers", return_value=[CPU_PROVIDER]), \
             patch.object(tidl_engine.ort, "InferenceSession") as create, \
             redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr:
            status = main(["health", "--provider", "tidl", "--format", "jsonl"])
        create.assert_not_called()
        self.assertEqual(status, 1)
        self.assertEqual(stdout.getvalue(), "")
        message = json.loads(stderr.getvalue())["message"]
        self.assertIn(CPU_PROVIDER, message)
        self.assertIn(TIDL_PROVIDER, message)

    def test_jury_respects_requested_provider_and_writes_no_result(self):
        folder = self.temp / "synthetic"
        make_fixture(folder, seed=91310000, repeats=1)
        output = self.temp / "result"
        completed = run_script(
            ROOT, folder, output, self.temp, RAD_SENTINEL_PROVIDER="tidl",
            RAD_SENTINEL_ARTIFACTS=str(self.temp / "missing"),
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("TIDL", completed.stderr)
        self.assertFalse((output / "sonuc.json").exists())

    def test_missing_or_empty_artifacts_stop_before_session(self):
        device = {"is_o1": True, "environment": "test"}
        with patch.object(tidl_engine, "detect_platform", return_value=device), \
             patch.object(tidl_engine.ort, "get_available_providers", return_value=[TIDL_PROVIDER, CPU_PROVIDER]), \
             patch.object(tidl_engine.ort, "InferenceSession") as create:
            for path, error in ((self.temp / "missing", FileNotFoundError), (self.temp, ValueError)):
                with self.assertRaisesRegex(error, "artifact"):
                    load_engine(RuntimeConfig(execution_provider="tidl", artifacts_path=path))
            create.assert_not_called()

    def test_cpu_only_session_is_rejected_even_if_tidl_advertised(self):
        with patch.object(tidl_engine, "detect_platform", return_value={"is_o1": True}), \
             patch.object(tidl_engine.ort, "get_available_providers", return_value=[TIDL_PROVIDER, CPU_PROVIDER]), \
             patch.object(tidl_engine, "check_artifacts"), \
             patch.object(tidl_engine.ort, "InferenceSession") as create:
            create.return_value.get_providers.return_value = [CPU_PROVIDER]
            with self.assertRaisesRegex(RuntimeError, CPU_PROVIDER):
                load_engine(RuntimeConfig(execution_provider="tidl"))
            self.assertEqual(create.call_args.kwargs["providers"], [TIDL_PROVIDER, CPU_PROVIDER])
            create.return_value.run.assert_not_called()

    def test_unsupported_board_is_rejected_despite_provider_list(self):
        with patch.object(tidl_engine, "detect_platform", return_value={"is_o1": False, "environment": "unsupported"}), \
             patch.object(tidl_engine.ort, "get_available_providers", return_value=[TIDL_PROVIDER, CPU_PROVIDER]), \
             patch.object(tidl_engine.ort, "InferenceSession") as create:
            with self.assertRaisesRegex(RuntimeError, "unsupported"):
                load_engine(RuntimeConfig(execution_provider="tidl"))
            create.assert_not_called()

    def test_absent_or_invalid_subgraph_timings_are_not_evidence(self):
        for counters in ({}, {"ts:subgraph_0_proc_start": 0},
                         {"ts:subgraph_0_proc_start": 5, "ts:subgraph_0_proc_end": 5},
                         {"ts:subgraph_0_proc_start": 1, "ts:subgraph_0_proc_end": float("inf")}):
            self.assertEqual(tidl_engine._subgraph_timings(counters), {})
        self.assertEqual(tidl_engine._subgraph_timings(
            {"ts:subgraph_7_proc_start": 10, "ts:subgraph_7_proc_end": 11}),
            {"ts:subgraph_7_proc_start": (10, 11)})

    def test_stale_counters_and_provider_loss_after_run_reject_output(self):
        engine = object.__new__(tidl_engine.TidlEngine)
        engine._session = Mock()
        engine._previous_timings = {"ts:subgraph_7_proc_start": (10, 11)}
        providers = [TIDL_PROVIDER, CPU_PROVIDER]
        engine._session.get_providers.return_value = providers
        engine._session.get_TI_benchmark_data.return_value = {
            "ts:subgraph_7_proc_start": 10, "ts:subgraph_7_proc_end": 11,
        }
        with patch.object(onnx_engine.OnnxEngine, "predict_logits"):
            with self.assertRaisesRegex(RuntimeError, "TI alt graf"):
                engine.predict_logits(Mock())
            self.assertEqual(engine.timed_subgraphs, 0)
            engine._session.get_providers.side_effect = [providers, [CPU_PROVIDER]]
            with self.assertRaisesRegex(RuntimeError, CPU_PROVIDER):
                engine.predict_logits(Mock())

    def test_model_hash_checked_before_opening_either_backend(self):
        bad = self.temp / "bad.onnx"
        bad.write_bytes(b"bad model")
        for provider in ("cpu", "tidl"):
            with patch.object(onnx_engine.ort, "InferenceSession") as create:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    load_engine(RuntimeConfig(execution_provider=provider, model_path=bad))
                create.assert_not_called()
