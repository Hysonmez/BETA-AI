"""Tek sinifli, ham ciktili YOLOX-s-lite'i AM67A icin TIDL ile derler. WSL'deki tidl-2204 icinde calisir.

    python derle.py <model.onnx> <kalibrasyon_klasoru> <cikis_klasoru>

Kalibrasyon egitim goruntuleriyle yapilir. Grafikte decode/NMS olmadigi icin meta-arch prototxt yoktur.
"""
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

model, kalib, cikis = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
boy = 640


def hazirla(yol):
    """BGR, 0-255, normalizasyon yok, letterbox sol ust, dolgu 114."""
    g = cv2.imread(str(yol))
    oran = min(boy / g.shape[0], boy / g.shape[1])
    y, x = round(g.shape[0] * oran), round(g.shape[1] * oran)
    t = np.full((boy, boy, 3), 114, np.uint8)
    t[:y, :x] = cv2.resize(g, (x, y))
    return np.ascontiguousarray(t.transpose(2, 0, 1)[None], dtype=np.float32)


yollar = sorted(p for p in kalib.iterdir() if p.suffix.lower() in (".jpg", ".png"))
assert len(yollar) >= 20, f"en az 20 kalibrasyon goruntusu bekleniyor, {len(yollar)} var"
girdiler = [hazirla(p) for p in yollar]
shutil.rmtree(cikis, ignore_errors=True)
cikis.mkdir(parents=True)

s = {
    "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
    "artifacts_folder": str(cikis),
    "tensor_bits": 8,
    "accuracy_level": 1,
    "debug_level": 1,
    "advanced_options:c7x_firmware_version": "11_00_00_00",
    "advanced_options:calibration_frames": len(girdiler),
    "advanced_options:calibration_iterations": 5,
    "advanced_options:quantization_scale_type": 4,
    "advanced_options:activation_clipping": 1,
    "advanced_options:weight_clipping": 1,
    "advanced_options:bias_calibration": 1,
    "advanced_options:add_data_convert_ops": 3,
}
for k, v in s.items():
    print(f"secenek {k} = {v}", flush=True)
for p in yollar:
    print(f"kalibrasyon {p.name}", flush=True)

o = ort.InferenceSession(str(model), providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                         provider_options=[s, {}])
ad = o.get_inputs()[0].name
for i, x in enumerate(girdiler, 1):
    print(f"--- kalibrasyon {i}/{len(girdiler)}", flush=True)
    o.run(None, {ad: x})
del o
print("DERLEME_TAMAM", flush=True)
