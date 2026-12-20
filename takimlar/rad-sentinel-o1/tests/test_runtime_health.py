"""Çevrimdışı çalışma denetiminin JSONL çıktısını ve hata yollarını sınar."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


HAS_RUNTIME = find_spec("numpy") is not None and find_spec("onnxruntime") is not None
if HAS_RUNTIME:
    import numpy as np

    from runtime.cli import main
    from src.infrastructure.inference import onnx_engine


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model/rad_sentinel.onnx"
METADATA = ROOT / "model/metadata.json"


@unittest.skipUnless(HAS_RUNTIME, "Sağlık testleri NumPy ve ONNX Runtime gerektirir.")
class RuntimeHealthTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def health(self, *args, success=False):
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            code = main(["health", "--format", "jsonl", *args])
        self.assertIs(type(code), int)
        if success:
            self.assertEqual(code, 0, err.getvalue())
            self.assertEqual(err.getvalue(), "")
            lines = out.getvalue().splitlines()
        else:
            self.assertNotEqual(code, 0)
            self.assertEqual(out.getvalue(), "")
            lines = err.getvalue().splitlines()
        self.assertEqual(len(lines), 1, lines)
        report = json.loads(lines[0], parse_constant=self.fail)
        self.assertIsInstance(report, dict)
        self.assertEqual(report["status"], "ok" if success else "error")
        if not success:
            for field in ("stage", "message"):
                self.assertIsInstance(report[field], str)
                self.assertTrue(report[field].strip())
        return report

    def test_real_cpu_health_with_synthetic_smoke(self):
        report = self.health(success=True)
        self.assertEqual(report["execution_provider"], "CPUExecutionProvider")
        self.assertEqual(report["data_origin"], "synthetic")
        checks = report["checks"]
        self.assertIsInstance(checks, dict)
        expected = {
            "model_file", "sha256", "preprocessing", "tensor_contract",
            "onnxruntime", "execution_provider", "synthetic_smoke",
        }
        self.assertFalse(expected.difference(checks))
        for name, passed in checks.items():
            self.assertIs(passed, True, name)

    def test_missing_files_never_fall_back_to_defaults(self):
        for option, name in (
            ("--model", "missing.onnx"),
            ("--metadata", "missing.json"),
            ("--preprocessing", "missing.json"),
        ):
            with self.subTest(option=option):
                self.health(option, str(self.folder / name))

    def test_malformed_metadata_and_invalid_preprocessing(self):
        for option, text in (("--metadata", "{"), ("--preprocessing", '{"input_shape":[6,11]}')):
            with self.subTest(option=option):
                path = self.folder / "invalid.json"
                path.write_text(text, encoding="utf-8")
                self.health(option, str(path))

    def test_sha_mismatch_rejected_before_session_creation(self):
        metadata = json.loads(METADATA.read_text(encoding="utf-8"))
        metadata["sha256"] = "0" * 64
        path = self.folder / "metadata.json"
        path.write_text(json.dumps(metadata), encoding="utf-8")
        with patch.object(onnx_engine, "cpu_session") as create:
            self.health("--metadata", str(path))
        create.assert_not_called()

    def test_corrupt_onnx_with_matching_sha_reaches_runtime_loader(self):
        metadata = json.loads(METADATA.read_text(encoding="utf-8"))
        payload = bytes(metadata["model_size_bytes"])
        metadata["sha256"] = sha256(payload).hexdigest()
        model = self.folder / MODEL.name
        manifest = self.folder / METADATA.name
        model.write_bytes(payload)
        manifest.write_text(json.dumps(metadata), encoding="utf-8")
        with patch.object(onnx_engine, "cpu_session", wraps=onnx_engine.cpu_session) as create:
            self.health("--model", str(model), "--metadata", str(manifest))
        create.assert_called_once_with(payload)

    def test_unavailable_provider_never_falls_back_to_cpu(self):
        self.health("--provider", "UnavailableExecutionProvider")

    def test_runtime_tensor_shape_mismatch_stops_before_smoke(self):
        real = onnx_engine.cpu_session(MODEL.read_bytes())
        for method, name, shape in (
            ("get_inputs", "features", [1, 65]),
            ("get_outputs", "logits", [1, 4]),
        ):
            with self.subTest(node=name):
                session = Mock(wraps=real)
                node = SimpleNamespace(name=name, shape=shape, type="tensor(float)")
                getattr(session, method).return_value = [node]
                with patch.object(onnx_engine, "cpu_session", return_value=session):
                    self.health()
                getattr(session, method).assert_called()
                session.run.assert_not_called()

    def test_smoke_failure_or_nonfinite_logits_fail_health(self):
        real = onnx_engine.cpu_session(MODEL.read_bytes())
        for failure in ("exception", "nan", "inf"):
            with self.subTest(failure=failure):
                session = Mock(wraps=real)
                if failure == "exception":
                    session.run.side_effect = RuntimeError("Deneme çıkarımı başarısız.")
                else:
                    session.run.return_value = [np.full((1, 5), float(failure), dtype=np.float32)]
                with patch.object(onnx_engine, "cpu_session", return_value=session):
                    self.health()
                session.run.assert_called_once()
                features = session.run.call_args.args[1]["features"]
                self.assertEqual(features.shape, (1, 66))
                self.assertEqual(features.dtype, np.float32)
                self.assertTrue(np.isfinite(features).all())
