#!/usr/bin/env python3
"""Exports the student to a fixed-shape ONNX (PC).

    python3 training/export_onnx.py --ckpt runs/distill/best.pt --out build/student.onnx
    python3 training/export_onnx.py --untrained --out build/student.onnx       # pipeline test (Faz 1)
    python3 training/export_onnx.py --baseline --out build/baseline_a.onnx     # baseline A, no training
    python3 training/export_onnx.py --teacher --out build/teacher_rand.onnx    # WideResNet50-2, no training
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn

from models import ResNet18Baseline, Student


class TrunkProjExport(nn.Module):
    """ImageNet trunk (stem, layer1-3) + 3x3 average + fixed projection, for the accelerator.
    The projection (an einsum in ResNet18Baseline / Projection, which TIDL does not support)
    becomes a bias-free 1x1 conv with the same weights. Used for baseline A (ResNet18) and for
    the untrained teacher (WideResNet50-2)."""

    def __init__(self, trunk, proj):    # proj: (C, D) matrix
        super().__init__()
        self.stem, self.layer1, self.layer2, self.layer3 = trunk.stem, trunk.layer1, trunk.layer2, trunk.layer3
        self.pool = nn.AvgPool2d(3, stride=1, padding=1)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.proj = nn.Conv2d(proj.shape[0], proj.shape[1], 1, bias=False)
        self.proj.weight.data = proj.t()[:, :, None, None].clone().float()

    def forward(self, x):
        x = self.layer1(self.stem(x))
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        return self.proj(torch.cat([self.pool(f2), self.up(self.pool(f3))], dim=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--untrained", action="store_true", help="ImageNet trunk + random head")
    ap.add_argument("--baseline", action="store_true",
                    help="baseline A (ImageNet ResNet18 + fixed random projection, no training)")
    ap.add_argument("--teacher", action="store_true",
                    help="untrained WideResNet50-2 + fixed random projection (eval: torch-teacher random)")
    ap.add_argument("--out", default="build/student.onnx", type=Path)
    ap.add_argument("--input-size", type=int, default=256, help="fixed input side (feature map = input/8)")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    if not (a.ckpt or a.untrained or a.baseline or a.teacher):
        ap.error("give --ckpt, --untrained, --baseline or --teacher")

    torch.manual_seed(0)
    ref_net = None                      # the original network the ONNX must match
    if a.baseline:
        ref_net = ResNet18Baseline(emb_dim=128)
        model = TrunkProjExport(ref_net, ref_net.proj)
    elif a.teacher:
        from eval_fewshot_pc import teacher_net
        ref_net = teacher_net("random", 128).eval()
        teacher, proj = ref_net[0], ref_net[1]
        model = TrunkProjExport(teacher, proj.W * proj.scale)    # random projection has zero mean
    else:
        model = Student(emb_dim=128, pretrained=a.untrained)
        if a.ckpt:
            model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    model.eval()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, a.input_size, a.input_size)
    torch.onnx.export(model, dummy, str(a.out), opset_version=a.opset,
                      input_names=["image"], output_names=["embedding"], do_constant_folding=True)
    onnx.save(onnx.shape_inference.infer_shapes(onnx.load(str(a.out))), str(a.out))
    m = onnx.load(str(a.out))
    onnx.checker.check_model(m)
    ops = sorted({n.op_type for n in m.graph.node})
    print(f"written {a.out}  nodes={len(m.graph.node)}  ops={ops}")

    import onnxruntime as ort
    x = torch.randn(1, 3, a.input_size, a.input_size)
    with torch.no_grad():
        ref = (ref_net or model)(x).numpy()     # baseline/teacher: compare with the einsum original
    got = ort.InferenceSession(str(a.out), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
    print(f"output {got.shape}, max |torch - onnx| = {np.abs(ref - got).max():.2e}")


if __name__ == "__main__":
    main()
