"""Tel segmentasyon modelini (tel_egit.py çıktısı) AM67A için TIDL'e derler (edgeai-tidl-tools 11_00_06_00).

Kalibrasyon takımın kendi DJI karelerinden yapılır (kartta göreceği görüntüler): kare 1280x720'ye küçültülür,
alttan 16 satır 114 ile doldurulur (1280x736), BGR 0-255.

  source tidl ortamı (TIDL_TOOLS_PATH)
  python3 derle_tel.py --onnx /root/hattat/tel/tel.onnx --kalibrasyon /root/hattat/veri/direk/train --cikis model/tel
"""
import argparse
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as rt

GIRIS_W, GIRIS_H = 1280, 736


def girdi(yol):
    img = cv2.resize(cv2.imread(str(yol)), (GIRIS_W, 720))
    img = np.pad(img, ((0, GIRIS_H - 720), (0, 0), (0, 0)), constant_values=114)
    return img.astype(np.float32).transpose(2, 0, 1)[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--kalibrasyon", required=True)
    ap.add_argument("--cikis", required=True)
    ap.add_argument("--adet", type=int, default=16)
    a = ap.parse_args()
    cikis = Path(a.cikis)
    artifacts = cikis / "artifacts"
    shutil.rmtree(artifacts, ignore_errors=True)
    artifacts.mkdir(parents=True)
    shutil.copy(a.onnx, cikis / "model.onnx")
    dosyalar = sorted(Path(a.kalibrasyon).glob("*.jpg"))
    random.Random(0).shuffle(dosyalar)
    secenekler = {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": str(artifacts),
        "tensor_bits": 8,
        "debug_level": 1,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": a.adet,
        "advanced_options:calibration_iterations": 12,
        "advanced_options:quantization_scale_type": 4,
        "advanced_options:add_data_convert_ops": 3,
        "advanced_options:c7x_firmware_version": "11_00_00_00",
    }
    so = rt.SessionOptions()
    so.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL
    oturum = rt.InferenceSession(str(cikis / "model.onnx"), sess_options=so,
                                 providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                 provider_options=[secenekler, {}])
    ad = oturum.get_inputs()[0].name
    for yol in dosyalar[:a.adet]:
        oturum.run(None, {ad: girdi(yol)})
    oturum = None
    shutil.rmtree(artifacts / "tempDir", ignore_errors=True)
    print("derleme bitti:", sorted(p.name for p in artifacts.iterdir()))
    allowed = artifacts / "allowedNode.txt"
    if allowed.exists():
        print("allowedNode.txt:", allowed.read_text().split()[:2])


if __name__ == "__main__":
    main()
