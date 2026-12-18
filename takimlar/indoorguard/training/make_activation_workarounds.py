#!/usr/bin/env python3
"""Build the SiLU-replacement variants of tidl_6pre.onnx used for TIDL probing.

Why: TIDL 11_00_06_00 corrupts graphs that contain more than one standalone
nonlinear activation (Sigmoid / HardSwish / Exp -> TIDL_BatchNormLayer).  SiLU
= Sigmoid + Mul, and the base YOLOv8 model has 57 of them.

Workarounds in this file replace every SiLU (Sigmoid+Mul pair) with operations
that TIDL fuses into TIDL_ConvolutionLayer:
  * Conv (3x3 depthwise, affine term) + Clip(0, max) [+ Add] + Mul.
  * 3x3 depthwise is required; a 1x1 depthwise Conv for the affine Clip gets
    folded into TIDL_BatchNormLayer again.
  * Clip must satisfy TIDL parser rule: min <= 0 and max > 0.  Negative-slope
    PWL ramps therefore use hi=EPS (1e-3) instead of 0.

Variants:
  hs        HardSwish-style: x * Clip(x/6 + 0.5, 0, 1)
  pwl3_eps  3-segment PWL approximation of SiLU, breakpoints [-0.64, 0.617],
            slopes [-0.0354, 0.5213, 1.0261].

Usage:
  python3 scripts/make_activation_workarounds.py \
      models/tidl_6pre.onnx OUT_DIR [--only hs|pwl3_eps]

Outputs: OUT_DIR/tidl_6pre_hs.onnx and OUT_DIR/tidl_6pre_pwl3_eps.onnx.
"""
import argparse
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper


def get_channel_counts(model):
    """Map tensor name -> channel count for 4D NCHW tensors."""
    inf = onnx.shape_inference.infer_shapes(model)
    shapes = {}
    for t in list(inf.graph.value_info) + list(inf.graph.output) + list(inf.graph.input):
        dims = [d.dim_value for d in t.type.tensor_type.shape.dim]
        if len(dims) == 4 and dims[1] > 0:
            shapes[t.name] = dims[1]
    return shapes


def find_silu_pairs(nodes):
    """Return {sigmoid_index: (x_name, mul_index, y_name)} and set of Mul indices."""
    pairs = {}
    skip = set()
    for i, n in enumerate(nodes):
        if n.op_type != "Sigmoid":
            continue
        x = n.input[0]
        sig = n.output[0]
        found = False
        for j, c in enumerate(nodes):
            if c.op_type == "Mul" and sig in c.input and x in c.input:
                pairs[i] = (x, j, c.output[0])
                skip.add(j)
                found = True
                break
        if not found:
            raise RuntimeError(f"Sigmoid {n.name} has no matching SiLU Mul")
    return pairs, skip


def make_hs_nodes(x, y, tag, C, inits):
    W = np.zeros((C, 1, 3, 3), np.float32)
    W[:, 0, 1, 1] = 1.0 / 6.0
    B = np.full((C,), 0.5, np.float32)
    inits += [
        numpy_helper.from_array(W, f"{tag}_W"),
        numpy_helper.from_array(B, f"{tag}_B"),
    ]
    return [
        helper.make_node(
            "Conv", [x, f"{tag}_W", f"{tag}_B"], [f"{tag}_aff"],
            name=f"{tag}_conv", group=C, kernel_shape=[3, 3], pads=[1, 1, 1, 1],
        ),
        helper.make_node("Clip", [f"{tag}_aff", "hs_clip_min", "hs_clip_max"],
                         [f"{tag}_clipped"], name=f"{tag}_clip"),
        helper.make_node("Mul", [x, f"{tag}_clipped"], [y], name=f"{tag}_mul"),
    ]


def make_pwl_nodes(x, y, tag, C, inits):
    ts = [-0.64, 0.617]
    slopes = [-0.0354, 0.5213, 1.0261]
    bounds = [-8.0] + ts + [ts[-1] + 64.0]
    eps = 1e-3
    nodes = []
    terms = []
    ramp_idx = 0
    for p, s in enumerate(slopes):
        s = float(s)
        L = bounds[p]
        U = bounds[p + 1] - L
        if abs(s) < 1e-6:
            continue
        rtag = f"{tag}_r{ramp_idx}"
        ramp_idx += 1
        W = np.zeros((C, 1, 3, 3), np.float32)
        W[:, 0, 1, 1] = s
        B = np.full((C,), -s * L, np.float32)
        if s < 0:
            lo = s * U
            hi = eps  # parser requires max > 0
        else:
            lo = 0.0
            hi = s * U
        inits += [
            numpy_helper.from_array(W, f"{rtag}_W"),
            numpy_helper.from_array(B, f"{rtag}_B"),
            numpy_helper.from_array(np.array(lo, np.float32), f"{rtag}_lo"),
            numpy_helper.from_array(np.array(hi, np.float32), f"{rtag}_hi"),
        ]
        nodes += [
            helper.make_node("Conv", [x, f"{rtag}_W", f"{rtag}_B"], [f"{rtag}_aff"],
                             name=f"{rtag}_conv", group=C, kernel_shape=[3, 3],
                             pads=[1, 1, 1, 1]),
            helper.make_node("Clip", [f"{rtag}_aff", f"{rtag}_lo", f"{rtag}_hi"],
                             [f"{rtag}_c"], name=f"{rtag}_clip"),
        ]
        terms.append(f"{rtag}_c")
    acc = terms[0]
    for k, t in enumerate(terms[1:]):
        out = y if k == len(terms) - 2 else f"{tag}_sum{k}"
        nodes.append(helper.make_node("Add", [acc, t], [out], name=f"{tag}_add{k}"))
        acc = out
    return nodes


def replace_silus(model, mode):
    m = onnx.ModelProto()
    m.CopyFrom(model)
    shapes = get_channel_counts(m)
    nodes = list(m.graph.node)
    prod = {}
    for n in nodes:
        for o in n.output:
            prod[o] = n
    inits_by_name = {t.name: t for t in m.graph.initializer}
    pairs, skip = find_silu_pairs(nodes)
    if not pairs:
        raise RuntimeError("no SiLU (Sigmoid+Mul) pairs found")

    if mode == "hs":
        # shared scalar Clip bounds
        m.graph.initializer.extend([
            numpy_helper.from_array(np.array(0.0, np.float32), "hs_clip_min"),
            numpy_helper.from_array(np.array(1.0, np.float32), "hs_clip_max"),
        ])
        maker = make_hs_nodes
    else:
        maker = make_pwl_nodes

    new_nodes = []
    added_inits = []
    count = 0
    for i, n in enumerate(nodes):
        if i in skip:
            continue
        if i in pairs:
            x, j, y = pairs[i]
            C = shapes.get(x)
            if C is None:
                C = numpy_helper.to_array(inits_by_name[prod[x].input[1]]).shape[0]
            if mode == "hs":
                tag = f"hs_{count}"
            else:
                tag = f"pw{count}"
            new_nodes += maker(x, y, tag, C, added_inits)
            count += 1
            continue
        new_nodes.append(n)

    if count != 57:
        print(f"WARNING: replaced {count} SiLU pairs (expected 57)", file=sys.stderr)
    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    m.graph.initializer.extend(added_inits)
    known = {i.name for i in m.graph.input} | {o.name for o in m.graph.output}
    known |= {t.name for t in m.graph.initializer}
    del m.graph.value_info[:]
    m2 = onnx.shape_inference.infer_shapes(m)
    for vi in m2.graph.value_info:
        if vi.name not in known:
            m.graph.value_info.append(vi)
    onnx.checker.check_model(m)
    return m, count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_model")
    ap.add_argument("out_dir")
    ap.add_argument("--only", choices=["hs", "pwl3_eps"])
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    base = onnx.load(args.base_model)
    modes = ["hs", "pwl3_eps"] if not args.only else [args.only]
    out_names = {"hs": "tidl_6pre_hs.onnx", "pwl3_eps": "tidl_6pre_pwl3_eps.onnx"}
    for mode in modes:
        m, cnt = replace_silus(base, mode)
        out = os.path.join(args.out_dir, out_names[mode])
        onnx.save(m, out)
        print(f"{mode}: replaced {cnt} SiLUs, nodes={len(m.graph.node)}, "
              f"inits={len(m.graph.initializer)}, saved {out}")


if __name__ == "__main__":
    main()
