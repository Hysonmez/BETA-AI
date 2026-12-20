"""Sentetik yol yamalarıyla küçük bir CNN eğitip iki çalışma biçimine aktarır."""
import json
import random
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from sentetik import road_patch

MODEL = Path(__file__).resolve().parents[1] / "model"


def train():
    rng = random.Random(501)
    labels = np.arange(600) % 3
    pixels = np.frombuffer(b"".join(road_patch(rng, label) for label in labels),
                           dtype=np.uint8).reshape(-1, 32, 32).astype(np.float32) / 255
    # İlk katmanda farklı eşiklerle koyu ve açık bölgeleri çıkar.
    gain = np.array([1, -1, 1, -1], dtype=np.float32)
    offset = np.array([-0.55, 0.4, -0.7, 0.28], dtype=np.float32)
    features = np.maximum(0, pixels[:, None] * gain[:, None, None] + offset[:, None, None])
    pooled = features.reshape(-1, 4, 8, 4, 8, 4).mean(axis=(3, 5)).reshape(-1, 256)
    target = np.eye(3, dtype=np.float32)[labels]
    weights = np.zeros((3, 256), dtype=np.float32)
    bias = np.zeros(3, dtype=np.float32)
    for _ in range(600):
        logits = pooled @ weights.T + bias
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        delta = (exp / exp.sum(axis=1, keepdims=True) - target) / len(labels)
        weights -= 4 * (delta.T @ pooled + 0.0001 * weights)
        bias -= 4 * delta.sum(axis=0)
    return {"gain": gain.reshape(4, 1, 1, 1), "offset": offset,
            "weights": weights, "bias": bias}


def export(params):
    nodes = [
        helper.make_node("Conv", ["road", "gain", "offset"], ["contrast"], kernel_shape=[1, 1]),
        helper.make_node("Relu", ["contrast"], ["positive"]),
        # İki 2x2 ortalama, TIDL'in desteklemediği 4x4 ortalamaya eşdeğer.
        helper.make_node("AveragePool", ["positive"], ["half"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("AveragePool", ["half"], ["pooled"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Flatten", ["pooled"], ["features"], axis=1),
        helper.make_node("Gemm", ["features", "weights", "bias"], ["logits"], transB=1),
    ]
    graph = helper.make_graph(
        nodes, "MediMotionSynthetic",
        [helper.make_tensor_value_info("road", TensorProto.FLOAT, [1, 1, 32, 32])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 3])],
        [numpy_helper.from_array(value, name) for name, value in params.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(onnx.shape_inference.infer_shapes(model), MODEL / "sentetik.onnx")
    compact = {name: value.flatten().tolist() for name, value in params.items()}
    (MODEL / "sentetik.json").write_text(json.dumps(compact), encoding="utf-8")


if __name__ == "__main__":
    export(train())
