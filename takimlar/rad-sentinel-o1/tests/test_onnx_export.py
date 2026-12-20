"""ONNX grafiği, mevcut FP32 ağırlıkları ve CPU skor eşdeğerliği."""

from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.application.features import FEATURE_NAMES
from src.application.preprocessing import Preprocessor
from src.infrastructure.inference.contract import METADATA, MODEL, PREPROCESSING, ROOT
from training.sessions import LABELS
from training.storage import REPORT, split_path


HAS_TOOLS = all(find_spec(name) for name in ("torch", "onnx", "onnxruntime", "sklearn", "numpy"))
if HAS_TOOLS:
    import numpy as np
    import onnx
    import torch

    from src.infrastructure.inference.onnx_engine import OnnxEngine
    from training.evaluate_mlp import CHECKPOINT, cpu_run, load_checkpoint
    from training.export_onnx import export_model, inspect_graph, verify_model
    from training.integrity import verified_development_windows
    from training.validate_onnx import compare_logits


@unittest.skipUnless(HAS_TOOLS, "PC dışa aktarım ortamı gerekli.")
class OnnxExportTests(unittest.TestCase):
    def test_saved_graph_has_static_fp32_io_and_expected_operators(self):
        graph = onnx.load(ROOT / MODEL)
        onnx.checker.check_model(graph, full_check=True)
        self.assertEqual([(s.domain, s.version) for s in graph.opset_import], [("", 17)])
        self.assertEqual([n.op_type for n in graph.graph.node],
                         ["Gemm", "Relu", "Gemm", "Relu", "Gemm"])
        for node, name, dims in (
            (graph.graph.input[0], "features", [1, 66]),
            (graph.graph.output[0], "logits", [1, 5]),
        ):
            self.assertEqual(node.name, name)
            tensor = node.type.tensor_type
            self.assertEqual(tensor.elem_type, onnx.TensorProto.FLOAT)
            self.assertEqual([d.dim_value for d in tensor.shape.dim], dims)
        self.assertEqual(sum(onnx.numpy_helper.to_array(t).size for t in graph.graph.initializer), 2757)

    def test_valid_onnx_with_dynamic_input_breaks_the_contract(self):
        graph = onnx.load(ROOT / MODEL)
        graph.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
        onnx.checker.check_model(graph)
        with self.assertRaisesRegex(ValueError, "statik"):
            inspect_graph(graph, ROOT)

    def test_manifest_matches_file_and_training_schema(self):
        meta = verify_model()
        self.assertEqual(meta["class_labels"], list(LABELS))
        self.assertEqual(meta["feature_order"], list(FEATURE_NAMES))
        self.assertEqual(meta["preprocessing_version"], "1.0.0")
        self.assertEqual(meta["parameter_count"], 2757)
        self.assertEqual(meta["model_size_bytes"], (ROOT / MODEL).stat().st_size)
        self.assertEqual(meta["sha256"], sha256((ROOT / MODEL).read_bytes()).hexdigest())
        self.assertEqual(meta["operator_counts"], {"Gemm": 3, "Relu": 2})

    def test_metadata_mismatch_is_rejected_by_checker(self):
        with TemporaryDirectory(dir=ROOT / "tests") as tmp:
            root = Path(tmp)
            for path in (MODEL, PREPROCESSING):
                (root / path).parent.mkdir(exist_ok=True)
                copyfile(ROOT / path, root / path)
            meta = verify_model()
            meta["parameter_count"] += 1
            (root / METADATA).write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "metadata"):
                verify_model(root)

    def test_class_or_score_difference_fails_even_if_other_check_passes(self):
        scores = np.array([[0, 0.000001, -1, -2, -3]], dtype=np.float32)
        for bad in (scores[:, [1, 0, 2, 3, 4]], scores + 0.1, scores * np.nan):
            with self.assertRaises(ValueError):
                compare_logits(scores, bad)

    def test_export_preserves_every_weight_and_checkpoint(self):
        if not (ROOT / CHECKPOINT).is_file():
            self.skipTest("Yerel PyTorch araştırma kaydı bulunmuyor.")
        with TemporaryDirectory(dir=ROOT / "tests") as tmp:
            root = Path(tmp)
            for path in (CHECKPOINT, PREPROCESSING, REPORT):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                copyfile(ROOT / path, root / path)
            export_model(root)
            self.assertEqual((root / CHECKPOINT).read_bytes(), (ROOT / CHECKPOINT).read_bytes())
            state = torch.load(root / CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"]
            weights = onnx.load(root / MODEL).graph.initializer
            self.assertEqual({t.name for t in weights}, set(state))
            for tensor in weights:
                np.testing.assert_array_equal(
                    onnx.numpy_helper.to_array(tensor), state[tensor.name].numpy()
                )

    def test_pytorch_and_onnx_match_on_all_validation_windows(self):
        if not (ROOT / CHECKPOINT).is_file() or not split_path(ROOT, "validation").is_dir():
            self.skipTest("Yerel araştırma kaydı ve doğrulama oturumları gerekli.")
        processor = Preprocessor.load(ROOT / PREPROCESSING)
        engine = OnnxEngine()
        with cpu_run(), torch.inference_mode(), patch(
            "training.integrity.split_path", wraps=split_path
        ) as calls:
            model, _ = load_checkpoint(ROOT, processor)
            self.assertFalse(model.training)
            expected, actual = [], []
            for records, _ in verified_development_windows(ROOT, processor.training_seed, "validation"):
                x = engine.prepare(records)
                expected.append(model(torch.from_numpy(x)).numpy())
                actual.append(engine.predict_logits(x))
        self.assertEqual({call.args[1] for call in calls.call_args_list}, {"validation"})
        self.assertEqual(len(expected), 200)
        results = compare_logits(np.concatenate(expected), np.concatenate(actual))
        self.assertEqual(results["logits_compared"], 1000)
        self.assertEqual(results["prediction_agreement"], 1.0)
        self.assertTrue(results["within_tolerance"])
