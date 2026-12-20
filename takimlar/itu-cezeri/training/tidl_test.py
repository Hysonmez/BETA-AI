#!/usr/bin/env python3
"""T3 Gemstone O1 (AM67A) -- ONNX -> TIDL derleme hatti.

Kullanim (container icinde, .edgeai venv aktifken, TIDL_TOOLS_PATH ve
LD_LIBRARY_PATH ayarliyken):

  python3 tidl_test.py export            # test modelini ONNX'e cevirir
  python3 tidl_test.py compile           # TIDL artefaktlarini uretir
  python3 tidl_test.py infer             # PC simulasyonunda TIDL ile calistirir

Ozel model icin:
  MODEL_ONNX=/yol/model.onnx H=384 W=512 CALIB_DIR=/yol/gorseller NUM_CALIB=45 python3 tidl_test.py compile
"""
import glob
import os
import sys

import numpy as np

H = int(os.environ.get("H", "384"))
W = int(os.environ.get("W", "512"))
OUT = os.environ.get("OUT", os.path.join(os.getcwd(), "t3work"))
ONNX_PATH = os.environ.get("MODEL_ONNX", os.path.join(OUT, "dce_test.onnx"))
ART_DIR = os.environ.get("ARTIFACTS", os.path.join(OUT, "artifacts"))
CALIB_DIR = os.environ.get("CALIB_DIR", "")
NUM_CALIB = int(os.environ.get("NUM_CALIB", "8"))
TENSOR_BITS = int(os.environ.get("TENSOR_BITS", "8"))


def build_model():
    import torch
    import torch.nn as nn

    class DW(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.dw = nn.Conv2d(cin, cin, 3, 1, 1, groups=cin)
            self.pw = nn.Conv2d(cin, cout, 1, 1, 0)

        def forward(self, x):
            return self.pw(self.dw(x))

    class DCETest(nn.Module):
        def __init__(self, c=16):
            super().__init__()
            self.act = nn.ReLU(inplace=False)
            self.e1 = DW(3, c)
            self.e2 = DW(c, c)
            self.e3 = DW(c, c)
            self.e4 = DW(c, c)
            self.e5 = DW(2 * c, c)
            self.e6 = DW(2 * c, c)
            self.e7 = DW(2 * c, 24)

        def forward(self, x):
            x1 = self.act(self.e1(x))
            x2 = self.act(self.e2(x1))
            x3 = self.act(self.e3(x2))
            x4 = self.act(self.e4(x3))
            x5 = self.act(self.e5(torch.cat([x3, x4], dim=1)))
            x6 = self.act(self.e6(torch.cat([x2, x5], dim=1)))
            r = torch.tanh(self.e7(torch.cat([x1, x6], dim=1)))
            rs = torch.chunk(r, 8, dim=1)
            for ri in rs:
                x = x + ri * (x * x - x)
            return x

    return DCETest()


def do_export():
    import torch

    os.makedirs(OUT, exist_ok=True)
    m = build_model().eval()
    dummy = torch.rand(1, 3, H, W)
    torch.onnx.export(
        m,
        dummy,
        ONNX_PATH,
        opset_version=13,
        input_names=["input"],
        output_names=["output"],
        do_constant_folding=True,
    )
    print("ONNX yazildi:", ONNX_PATH)
    try:
        import onnx
        from onnxsim import simplify

        model = onnx.load(ONNX_PATH)
        model_s, ok = simplify(model)
        if ok:
            onnx.save(model_s, ONNX_PATH)
            print("onnxsim ile sadelestirildi")
    except Exception as e:  # noqa
        print("onnxsim atlandi:", e)


def load_calib():
    files = []
    if CALIB_DIR:
        for ext in ("png", "jpg", "jpeg"):
            files += sorted(glob.glob(os.path.join(CALIB_DIR, "*." + ext)))
    batch = []
    if files:
        import cv2

        for f in files[:NUM_CALIB]:
            im = cv2.imread(f)
            im = cv2.cvtColor(cv2.resize(im, (W, H)), cv2.COLOR_BGR2RGB)
            batch.append((im.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
        print(f"{len(batch)} gercek kalibrasyon goruntusu yuklendi")
    else:
        rng = np.random.default_rng(0)
        for _ in range(NUM_CALIB):
            batch.append((rng.random((1, 3, H, W)) * 0.4).astype(np.float32))
        print("UYARI: CALIB_DIR yok -> rastgele karanlik goruntu (sadece hat testi icin)")
    return batch


def do_compile():
    import onnxruntime as ort

    assert "TIDLCompilationProvider" in ort.get_available_providers(), (
        "TIDL saglayicisi yok - TIDL_TOOLS_PATH/LD_LIBRARY_PATH ve onnxruntime-tidl kontrol et"
    )
    os.makedirs(ART_DIR, exist_ok=True)
    calib = load_calib()
    opts = {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": ART_DIR,
        "tensor_bits": TENSOR_BITS,
        "accuracy_level": 1,
        "debug_level": 1,
        "advanced_options:calibration_frames": len(calib),
        "advanced_options:calibration_iterations": 3,
    }
    so = ort.SessionOptions()
    sess = ort.InferenceSession(
        ONNX_PATH,
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[opts, {}],
        sess_options=so,
    )
    name = sess.get_inputs()[0].name
    for i, x in enumerate(calib):
        sess.run(None, {name: x})
        print("kalibrasyon", i + 1, "/", len(calib))
    print("Artefaktlar:", ART_DIR)
    for f in sorted(os.listdir(ART_DIR)):
        print("  ", f)


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)


def do_infer():
    import onnxruntime as ort

    x = load_calib()[0]
    cpu = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    name = cpu.get_inputs()[0].name
    ref = cpu.run(None, {name: x})[0]
    opts = {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": ART_DIR,
        "debug_level": 0,
    }
    so = ort.SessionOptions()
    tidl = ort.InferenceSession(
        ONNX_PATH,
        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[opts, {}],
        sess_options=so,
    )
    out = tidl.run(None, {name: x})[0]
    print(
        "CPU(FP32) vs TIDL(%d bit) -> PSNR: %.2f dB, max |fark|: %.4f"
        % (TENSOR_BITS, psnr(ref, out), float(np.abs(ref - out).max()))
    )


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"export": do_export, "compile": do_compile, "infer": do_infer}.get(
        mode, lambda: print(__doc__)
    )()