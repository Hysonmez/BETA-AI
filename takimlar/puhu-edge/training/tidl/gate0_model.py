#!/usr/bin/env python3
"""Sabit ağırlıklar ve derlemeden bağımsız bir sınama girdisi üret."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main():
    folder = Path("gate0")
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(722)
    shape = (1, 3, 224, 224)
    weights = rng.normal(0, 0.15, (8, 3, 3, 3)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["conv_out"], name="conv",
                          kernel_shape=[3, 3], pads=[1]*4),
         helper.make_node("Relu", ["conv_out"], ["y"], name="relu")],
        "gate0",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 224, 224])],
        [numpy_helper.from_array(weights, "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    onnx.save(onnx.shape_inference.infer_shapes(model), folder / "model.onnx")
    np.save(folder / "input.npy", rng.random(shape, dtype=np.float32))
    # Sadece bu küçük örnek için sentetik kalibrasyon verisi.
    np.save(folder / "kalibrasyon.npy", rng.random((8, *shape), dtype=np.float32))


if __name__ == "__main__":
    main()
