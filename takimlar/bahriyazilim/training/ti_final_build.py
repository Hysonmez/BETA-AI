"""Split and compile the frozen STABIL transition model, batch one.

The CPU graphs and the 1x1 TIDL graph are generated from the same pinned
network. Calibration uses DMIAN-06..09 only. Run --help for each subcommand.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

MODEL = "0996cfa50687131326459dc0488281583ba478d404592402c6b2436f691de85c"
CAL = "1ca3ee56efbe262c736b0707ed3969a744a2ed136fe0ce938c95fd5b51978b2d"
TI_FILES = ("allowedNode.txt", "onnxrtMetaData.txt", "subgraph_0_tidl_net.bin",
            "subgraph_0_tidl_io_1.bin")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_graphs(original, out):
    import onnx
    from onnx import helper as h, numpy_helper as nh

    if sha(original) != MODEL:
        raise ValueError("unexpected transition model")
    base = onnx.load(str(original))
    for endpoint in (base.graph.input[0], base.graph.output[0]):
        endpoint.type.tensor_type.shape.dim[0].dim_value = 1
    graph = onnx.shape_inference.infer_shapes(base).graph
    nodes = graph.node
    info = {v.name: v for v in graph.value_info}
    arrays = {v.name: nh.to_array(v) for v in graph.initializer}

    def save(name, ops, inputs, outputs, constants):
        net = h.make_model(h.make_graph(ops, name, inputs, outputs, constants),
                           opset_imports=[h.make_opsetid("", 13)], ir_version=7)
        net = onnx.shape_inference.infer_shapes(net)
        onnx.checker.check_model(net)
        onnx.save(net, str(out / (name + ".onnx")))

    # Preserve original feature, scale and nonlinear postprocessing formulas.
    scale = info["/Sqrt_output_0"]
    feature = info["/Clip_output_0"]
    save("pre", [nodes[0], *nodes[4:163]], graph.input, [feature, scale], [graph.initializer[0]])
    save("post", [*nodes[1:4], *nodes[173:208], *nodes[218:]],
         [info[nodes[172].output[0]], info[nodes[217].output[0]], scale], graph.output, [])

    ops, tensors = [], []
    last = "x"
    for index in (0, 3, 5, 7):
        w0, w1 = [arrays[f"models.{k}.mlp.{index}.weight"] for k in range(2)]
        b0, b1 = [arrays[f"models.{k}.mlp.{index}.bias"] for k in range(2)]
        # Only the first affine transformation shares an input. The remaining
        # block diagonal operators never mix the two networks.
        kernel = (np.concatenate([w0, w1]) if index == 0 else
                  np.block([[w0, np.zeros_like(w0)], [np.zeros_like(w1), w1]]))
        layer = f"v{index}" if index != 7 else "logits"
        w, b = f"W{index}", f"b{index}"
        tensors += [nh.from_array(kernel[:, :, None, None], w), nh.from_array(np.r_[b0, b1], b)]
        ops.append(h.make_node("Conv", [last, w, b], [layer], name=layer, kernel_shape=[1, 1],
                               pads=[0] * 4, strides=[1, 1]))
        last = layer
        if index != 7:
            ops.append(h.make_node("Sigmoid", [layer], [layer+"s"], name=layer+"s"))
            last = layer+"m"
            ops.append(h.make_node("Mul", [layer, layer+"s"], [last], name=last))
    save("core", ops, [h.make_tensor_value_info("x", 1, [1, 548, 1, 1])],
         [h.make_tensor_value_info("logits", 1, [1, 30, 1, 1])], tensors)


def calibration(raw_features):
    """Calibration-only boundary probes. Never transform benchmark inputs."""
    values = np.asarray(raw_features)
    if values.shape != (96, 548) or not np.isfinite(values).all() or np.max(np.abs(values)) > 6.0:
        raise ValueError("invalid calibration features")
    peak = np.max(np.abs(values), axis=1, keepdims=True)
    if np.min(peak) <= 0:
        raise ValueError("missing calibration signal")
    return np.clip(values * 6.0 / peak, -6.0, 6.0).astype("<f4")


def prepare(cal, out):
    import onnxruntime as ort
    from training.continuous110 import continuous

    if sha(cal) != CAL:
        raise ValueError("use the frozen 96 DMIAN-06..09 calibration windows")
    out.mkdir(exist_ok=False, parents=True)
    original = Path(__file__).resolve().parents[1] / "model/v20/transition.onnx"
    make_graphs(original, out)
    shutil.copyfile(original, out / "transition.onnx")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    pre = ort.InferenceSession(str(out / "pre.onnx"), sess_options=opts,
                               providers=["CPUExecutionProvider"])
    raw = np.load(cal, allow_pickle=False)
    features = np.concatenate([pre.run(None, {"raw": v[None]})[0] for v in raw])
    np.save(out / "calibration.npy", calibration(features), allow_pickle=False)
    history = []
    for _, ix, _, x in continuous():
        for j in ix:
            end = (int(j) + 1) * 10
            history.append(x[end - 200:end])
    windows = np.asarray(history, dtype="<f4")
    if windows.shape != (173, 200, 6) or not np.isfinite(windows).all():
        raise ValueError("expected 173 non-calibration histories")
    np.save(out / "windows.npy", windows, allow_pickle=False)
    shutil.copyfile(Path(__file__), out / "build.py")


def compile_ti(root, bits):
    import onnxruntime as ort

    if sha(root / "transition.onnx") != MODEL:
        raise ValueError("unrecognized model")
    cal = np.load(root / "calibration.npy", allow_pickle=False)
    if cal.shape != (96, 548) or not np.isfinite(cal).all():
        raise ValueError("invalid calibration input")
    path = (root / f"tidl{bits}").resolve()
    path.mkdir(exist_ok=False)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    cfg = {"artifacts_folder": str(path), "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
           "debug_level": 1, "min_subgraph_size": 1, "tensor_bits": bits, "accuracy_level": 9,
           "advanced_options:activation_clipping": 0, "advanced_options:bias_calibration": 0,
           "advanced_options:weight_clipping": 0, "advanced_options:calibration_frames": len(cal),
           "advanced_options:calibration_iterations": 3,
           "advanced_options:c7x_firmware_version": "11_00_00_00"}
    session = ort.InferenceSession(str((root / "core.onnx").resolve()), sess_options=opts,
                                   providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                   provider_options=[cfg, {}])
    session.disable_fallback()
    if session.get_providers()[0] != "TIDLExecutionProvider":
        raise RuntimeError("TI compiler missing")
    for v in cal:
        session.run(None, {"x": v.reshape(1, 548, 1, 1)})
    del session
    if not all((path / f).is_file() for f in TI_FILES):
        raise RuntimeError("incomplete TIDL files")
    if (path / "allowedNode.txt").read_text().split() != ["1", "10", *map(str, range(10))]:
        raise RuntimeError("expected one group containing all ten MLP nodes")
    print("TIDL", bits, "core compiled")


def package(root, out):
    out.mkdir(parents=True, exist_ok=False)
    for name in ("core.onnx", "transition.onnx", "pre.onnx", "post.onnx", "windows.npy"):
        shutil.copyfile(root / name, out / name)
    for mode in ("tidl8", "tidl16"):
        (out / mode).mkdir()
        for name in TI_FILES:
            shutil.copyfile(root / mode / name, out / mode / name)
    meta = dict(model=MODEL, calibration_raw=CAL,
                calibration_probes=sha(root / "calibration.npy"),
                files={str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file()})
    (out / "hashes.json").write_text(json.dumps(meta, indent=2) + "\n")
    shutil.copyfile(Path(__file__).with_name("ti_final_run.py"), out / "ti_final_run.py")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(dest="task", required=True)
    generate = commands.add_parser("prepare")
    generate.add_argument("cal", type=Path)
    generate.add_argument("new_output", type=Path)
    compile_cmd = commands.add_parser("compile")
    compile_cmd.add_argument("bits", type=int, choices=(8, 16))
    collect = commands.add_parser("package")
    collect.add_argument("root", type=Path)
    collect.add_argument("new_output", type=Path)
    args = cli.parse_args()
    if args.task == "prepare":
        prepare(args.cal, args.new_output)
    elif args.task == "compile":
        compile_ti(Path.cwd(), args.bits)
    else:
        package(args.root, args.new_output)
