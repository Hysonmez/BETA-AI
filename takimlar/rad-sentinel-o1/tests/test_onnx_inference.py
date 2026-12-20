"""Yerel ONNX çıkarımını bellekte üretilen sentetik pencerelerle sınar."""

from importlib.util import find_spec
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest

from simulation.engine import EnvironmentalSensorSimulator, Fault
from src.application import ModelInferenceProvider
from src.application.preprocessing import Preprocessor
from src.application.window import EnvironmentalWindow, WindowPrediction
from src.domain import DataOrigin, PredictionResult, SensorReading
from src.infrastructure import InMemoryMeasurementRepository
from src.interfaces import build_service


HAS_RUNTIME = find_spec("numpy") is not None and find_spec("onnxruntime") is not None
if HAS_RUNTIME:
    import numpy as np

    from src.infrastructure.inference.onnx_engine import OnnxEngine


ROOT = Path(__file__).resolve().parents[1]
MODEL = Path("model/rad_sentinel.onnx")
METADATA = Path("model/metadata.json")
CONFIG = Path("configs/preprocessing.json")
LABELS = (
    "valid_record", "missing_record", "duplicate_record", "invalid_format",
    "timestamp_inconsistent",
)


@unittest.skipUnless(HAS_RUNTIME, "ONNX çıkarım testleri NumPy ve ONNX Runtime gerektirir.")
class OnnxInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = OnnxEngine()
        cls.processor = Preprocessor.load(ROOT / CONFIG)
        cls.simulator = EnvironmentalSensorSimulator(seed=231)

    def test_cpu_and_class_order(self):
        self.assertIsInstance(self.engine, ModelInferenceProvider)
        self.assertEqual(self.engine.providers, ("CPUExecutionProvider",))
        self.assertEqual(self.engine.class_labels, LABELS)

    def test_service_preserves_original_window_with_injected_provider(self):
        readings = tuple(self.simulator.generate(6))
        window = EnvironmentalWindow(observations=readings, data_origin=DataOrigin.SIMULATED)
        repository = InMemoryMeasurementRepository()
        service = build_service(
            mode="replay", repository=repository, readings=[window], inference=self.engine,
        )
        collected = service.collect_one()
        result = service.predict(collected)
        self.assertIs(result.reading, window)
        self.assertIs(result.reading.observations, readings)
        self.assertEqual(repository.readings, (window,))
        self.assertIsNone(service.collect_one())

    def test_window_order_logits_and_class_mapping(self):
        for fault in (None, *Fault):
            with self.subTest(fault=fault):
                records = tuple(
                    sample
                    for row in self.simulator.generate(7)
                    for sample in self.simulator.apply_fault(row, fault if row.sequence == 3 else None)
                )[:6]
                x = self.engine.prepare(records)
                self.assertEqual(x.dtype, np.float32)
                self.assertEqual(x.shape, (1, 66))
                expected = [v for row in self.processor.prepare(records) for v in row]
                np.testing.assert_array_equal(x, np.array([expected], dtype=np.float32))

                logits = self.engine.predict_logits(x)
                self.assertEqual(logits.shape, (1, 5))
                self.assertEqual(logits.dtype, np.float32)
                self.assertTrue(np.isfinite(logits).all())
                window = EnvironmentalWindow(observations=records, data_origin=DataOrigin.SIMULATED)
                prediction = self.engine.predict(window)
                self.assertIsInstance(prediction, PredictionResult)
                self.assertIsInstance(prediction, WindowPrediction)
                self.assertIs(prediction.reading, window)
                self.assertEqual(prediction.logits, tuple(logits[0]))
                index = int(logits[0].argmax())
                self.assertIs(type(prediction.value), float)
                self.assertEqual(prediction.value, float(index))
                self.assertEqual(prediction.class_label, LABELS[index])
                self.assertIsNone(prediction.uncertainty)

    def test_scalar_and_wrong_window_lengths_rejected(self):
        with self.assertRaises(TypeError):
            self.engine.predict(SensorReading())
        for count in (5, 7):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.engine.prepare(tuple(self.simulator.generate(count)))

    def test_logits_reject_wrong_type_shape_or_nonfinite_input(self):
        x = np.zeros((1, 66), dtype=np.float32)
        for bad in (x.tolist(), x.astype(np.float64), x.astype(np.int32)):
            with self.subTest(dtype=getattr(bad, "dtype", "list")), self.assertRaises(TypeError):
                self.engine.predict_logits(bad)
        for shape in ((66,), (6, 11), (1, 65), (2, 66)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.engine.predict_logits(np.zeros(shape, dtype=np.float32))
        for value in (np.nan, np.inf, -np.inf):
            x[0, -1] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.engine.predict_logits(x)

    def copy_bundle(self, missing=None):
        temp = TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        for path in (MODEL, METADATA, CONFIG):
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            if path != missing:
                copyfile(ROOT / path, root / path)
        return root

    def test_missing_files_rejected_without_fallback(self):
        for missing in (MODEL, METADATA, CONFIG):
            with self.subTest(missing=missing):
                root = self.copy_bundle(missing)
                with self.assertRaises(FileNotFoundError):
                    OnnxEngine(root=root)

    def test_changed_model_with_same_size_rejected(self):
        root = self.copy_bundle()
        model = root / MODEL
        payload = bytearray(model.read_bytes())
        payload[-1] ^= 1
        model.write_bytes(payload)
        with self.assertRaises(ValueError):
            OnnxEngine(root=root)

    def test_changed_metadata_rejected(self):
        root = self.copy_bundle()
        path = root / METADATA
        original = json.loads(path.read_text(encoding="utf-8"))
        changes = {
            "class_labels": original["class_labels"][::-1],
            "feature_order": original["feature_order"][::-1],
            "input_name": "other_features",
            "output_name": "other_logits",
            "sha256": "0" * 64,
        }
        for key, value in changes.items():
            with self.subTest(key=key):
                path.write_text(json.dumps({**original, key: value}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    OnnxEngine(root=root)

    def test_valid_but_changed_preprocessing_rejected(self):
        root = self.copy_bundle()
        path = root / CONFIG
        config = json.loads(path.read_text(encoding="utf-8"))
        config["transformations"]["zscore"]["humidity_pct"]["mean"] += 1.0
        path.write_text(json.dumps(config), encoding="utf-8")
        Preprocessor.load(path)  # Şema geçerli, ancak ölçekler modelle uyuşmuyor.
        with self.assertRaises(ValueError):
            OnnxEngine(root=root)

    def test_fresh_process_without_training_packages_or_network(self):
        program = dedent("""
            import sys

            sys.modules.update(dict.fromkeys(("torch", "onnx", "sklearn", "training")))

            def deny_network(event, args):
                # Windows'ta platform.system() yerel bilgisayar adını okur.
                if event.startswith("socket.") and event != "socket.gethostname":
                    raise AssertionError(event)

            sys.addaudithook(deny_network)
            from simulation.engine import EnvironmentalSensorSimulator
            from src.application.window import EnvironmentalWindow
            from src.domain import DataOrigin
            from src.infrastructure.inference.onnx_engine import OnnxEngine

            records = tuple(EnvironmentalSensorSimulator(seed=75).generate(6))
            window = EnvironmentalWindow(observations=records, data_origin=DataOrigin.SIMULATED)
            print(OnnxEngine().predict(window).class_label)
        """)
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-c", program],
            cwd=ROOT, capture_output=True, encoding="utf-8", timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(result.stdout.strip(), LABELS)
