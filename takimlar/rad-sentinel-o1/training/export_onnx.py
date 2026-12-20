"""Mevcut MLP ağırlıklarını tek pencerelik FP32 ONNX modeline aktarır."""

import argparse
from collections import Counter
from io import BytesIO
import json
from math import prod
from pathlib import Path

import numpy as np
import onnx
from onnx import checker, helper, numpy_helper, shape_inference
import torch

from src.application.features import FEATURE_NAMES, INPUT_SHAPE
from src.application.preprocessing import DATASET_VERSION, PREPROCESSING_VERSION, Preprocessor
from src.infrastructure.inference.contract import (
    CONTRACT_KEY, INPUT_NAME, INPUT_SIZE, METADATA, MODEL, MODEL_VERSION, OPSET,
    OUTPUT_NAME, OUTPUT_SIZE, PREPROCESSING, ROOT, canonical, manifest, preprocessing_digest,
)
from .evaluate_mlp import cpu_run, load_checkpoint
from .models.mlp import LAYER_SIZES
from .sessions import LABELS


def _tensor_info(values, expected_name: str, shape: tuple[int, ...]) -> tuple[str, list[int], str]:
    if len(values) != 1 or values[0].name != expected_name:
        raise ValueError(f"Tek tensör bekleniyor: {expected_name}")
    tensor = values[0].type.tensor_type
    dims = [dim.dim_value for dim in tensor.shape.dim]
    if tuple(dims) != shape or tensor.elem_type != onnx.TensorProto.FLOAT:
        raise ValueError(f"{expected_name} için statik FP32 şekli uyuşmuyor.")
    return values[0].name, dims, "float32"


def inspect_graph(model: onnx.ModelProto, root: Path) -> dict:
    """Gerçek grafiği, sabit boyutları, ağırlıkları ve Gemm özniteliklerini denetler."""
    checker.check_model(model, full_check=True)
    if [(item.domain, item.version) for item in model.opset_import] != [("", OPSET)]:
        raise ValueError("ONNX opset sözleşmesi uyuşmuyor.")
    graph = model.graph
    in_name, in_shape, in_type = _tensor_info(graph.input, INPUT_NAME, INPUT_SIZE)
    out_name, out_shape, out_type = _tensor_info(graph.output, OUTPUT_NAME, OUTPUT_SIZE)
    operators = [node.op_type for node in graph.node]
    if operators != ["Gemm", "Relu", "Gemm", "Relu", "Gemm"]:
        raise ValueError("Beklenmeyen MLP işlem sırası.")

    tensors = {t.name: t for t in graph.initializer}
    sizes = list(zip(LAYER_SIZES, LAYER_SIZES[1:]))
    gemm = []
    for node, (width, units) in zip(graph.node[::2], sizes, strict=True):
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        params = {"transA": 0, "transB": 0, "alpha": 1.0, "beta": 1.0, **attrs}
        weight, bias = (tensors[name] for name in node.input[1:])
        if (
            params != {"transA": 0, "transB": 1, "alpha": 1.0, "beta": 1.0}
            or tuple(weight.dims) != (units, width) or tuple(bias.dims) != (units,)
        ):
            raise ValueError("Gemm ağırlık boyutları veya öznitelikleri uyuşmuyor.")
        gemm.append({**params, "weight_shape": list(weight.dims), "bias_shape": list(bias.dims)})
    if len(tensors) != 6 or any(
        t.data_type != onnx.TensorProto.FLOAT or not np.isfinite(numpy_helper.to_array(t)).all()
        for t in tensors.values()
    ):
        raise ValueError("Altı sonlu FP32 parametre tensörü bekleniyor.")
    return {
        "model_name": MODEL.stem,
        "model_version": MODEL_VERSION,
        "framework": "PyTorch",
        "framework_version": model.producer_version,
        "format": "ONNX",
        "opset": model.opset_import[0].version,
        "ir_version": model.ir_version,
        "input_name": in_name, "input_shape": in_shape, "input_dtype": in_type,
        "output_name": out_name, "output_shape": out_shape, "output_dtype": out_type,
        "output_kind": "logits",
        "class_labels": list(LABELS),
        "feature_order": list(FEATURE_NAMES),
        "window_shape": list(INPUT_SHAPE),
        "flatten_order": "C",
        "preprocessing_version": PREPROCESSING_VERSION,
        "preprocessing_sha256": preprocessing_digest(root),
        "dataset_version": DATASET_VERSION,
        "data_origin": "synthetic",
        "parameter_count": sum(prod(t.dims) for t in tensors.values()),
        "operators": operators,
        "operator_counts": dict(Counter(operators)),
        "gemm": gemm,
    }


def verify_model(root: Path = ROOT) -> dict:
    """Diskteki grafiği, gömülü sözleşmeyi ve bağımsız JSON dosyasını karşılaştırır."""
    payload = (root / MODEL).read_bytes()
    model = onnx.load_model_from_string(payload)
    actual = inspect_graph(model, root)
    props = {prop.key: prop.value for prop in model.metadata_props}
    metadata = json.loads((root / METADATA).read_text(encoding="utf-8"))
    if (
        props.get(CONTRACT_KEY) != canonical(actual)
        or canonical(metadata) != canonical(manifest(actual, payload))
    ):
        raise ValueError("Model, ön işleme ve metadata eşleşmiyor.")
    return metadata


@cpu_run()
def export_model(root: Path = ROOT) -> dict:
    processor = Preprocessor.load(root / PREPROCESSING)
    model, checkpoint = load_checkpoint(root, processor)
    model.eval()
    stream = BytesIO()
    with torch.no_grad():
        torch.onnx.export(
            model, torch.zeros(INPUT_SIZE, dtype=torch.float32), stream,
            input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
            opset_version=OPSET, dynamic_axes=None, dynamo=False, export_params=True,
        )
    graph = shape_inference.infer_shapes(
        onnx.load_model_from_string(stream.getvalue()), strict_mode=True
    )
    contract = inspect_graph(graph, root)
    state = checkpoint["state_dict"]
    if {t.name for t in graph.graph.initializer} != set(state):
        raise ValueError("Dışa aktarılan parametre adları checkpoint ile uyuşmuyor.")
    for tensor in graph.graph.initializer:
        if not np.array_equal(numpy_helper.to_array(tensor), state[tensor.name].numpy()):
            raise ValueError(f"{tensor.name} checkpoint ağırlığıyla uyuşmuyor.")
    helper.set_model_props(graph, {CONTRACT_KEY: canonical(contract)})
    payload = graph.SerializeToString()
    checker.check_model(payload, full_check=True)
    (root / MODEL).parent.mkdir(parents=True, exist_ok=True)
    (root / MODEL).write_bytes(payload)
    metadata = json.dumps(manifest(contract, payload), ensure_ascii=False, indent=2, allow_nan=False)
    (root / METADATA).write_text(metadata + "\n", encoding="utf-8", newline="\n")
    return verify_model(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Dosyaları değiştirmeden doğrula.")
    args = parser.parse_args()
    metadata = verify_model() if args.check else export_model()
    print(MODEL.as_posix(), metadata["model_size_bytes"], "bayt")
    print("SHA-256", metadata["sha256"])
    print("İşlemler", metadata["operators"])


if __name__ == "__main__":
    main()
