#!/usr/bin/env python3
"""Extract the bisection submodels from tidl_6pre.onnx.

Usage: build_submodels.py <tidl_6pre.onnx> <outdir>
Creates:
  sub_model0.onnx: output = /model.0/act/Mul_output_0
  sub_model1.onnx: output = /model.1/act/Mul_output_0
  sub_model2.onnx: output = /model.2/cv2/act/Mul_output_0
"""
import sys, pathlib
from onnx.utils import extract_model
src = sys.argv[1]; out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
for name, output in [
    ("sub_model0", "/model.0/act/Mul_output_0"),
    ("sub_model1", "/model.1/act/Mul_output_0"),
    ("sub_model2", "/model.2/cv2/act/Mul_output_0"),
]:
    extract_model(src, str(out / f"{name}.onnx"), ["images"], [output])
    print("wrote", out / f"{name}.onnx")
