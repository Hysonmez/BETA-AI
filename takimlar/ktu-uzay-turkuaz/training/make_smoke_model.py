#!/usr/bin/env python3
"""Writes a random-weight placeholder network with the student's I/O contract.

Input "image" (1,3,256,256) -> output "embedding" (1,128,32,32). Only for testing the board
pipeline (evaluate.py, calistir.py) before the trained student exists. Needs `onnx` only.

    python3 training/make_smoke_model.py --out model
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def conv(name, x, cin, cout, k, stride, rng, relu=True):
    w = (rng.normal(size=(cout, cin, k, k)) * np.sqrt(2.0 / (cin * k * k))).astype(np.float32)
    b = np.zeros(cout, np.float32)
    inits = [numpy_helper.from_array(w, f"{name}_w"), numpy_helper.from_array(b, f"{name}_b")]
    nodes = [helper.make_node("Conv", [x, f"{name}_w", f"{name}_b"], [f"{name}_c"],
                              kernel_shape=[k, k], strides=[stride, stride], pads=[k // 2] * 4)]
    out = f"{name}_c"
    if relu:
        nodes.append(helper.make_node("Relu", [out], [f"{name}_r"]))
        out = f"{name}_r"
    return nodes, inits, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="model")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    nodes, inits, x = [], [], "image"
    for name, cin, cout, k, s, relu in [("c1", 3, 32, 3, 2, True), ("c2", 32, 64, 3, 2, True),
                                        ("c3", 64, 128, 3, 2, True), ("head", 128, 128, 3, 1, False)]:
        n, i, x = conv(name, x, cin, cout, k, s, rng, relu)
        nodes += n
        inits += i
    nodes.append(helper.make_node("Identity", [x], ["embedding"]))
    g = helper.make_graph(
        nodes, "smoke_student",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 256, 256])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, 128, 32, 32])],
        inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], producer_name="turkuaz-smoke")
    m.ir_version = 8
    onnx.checker.check_model(m)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    onnx.save(m, out / "student.onnx")
    (out / "model.json").write_text(json.dumps({
        "version": "smoke-random-0",
        "onnx": "student.onnx",
        "artifacts": "artifacts",
        "input_size": 256, "emb_dim": 128, "map_size": 32,
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
        "note": "random weights, pipeline test only",
    }, indent=2) + "\n", encoding="utf-8")
    print("written", out / "student.onnx")


if __name__ == "__main__":
    main()
