#!/usr/bin/env python3
"""QR modelini (model.onnx + model.prototxt) TIDL ile INT8 olarak derler; çıktı model/artifacts/ altına.

PC'de, TI edgeai-tidl-tools 11_00_06_00 Docker container'ı içinde çalışır (SOC=am67a):
  export SOC=am67a && source ./setup.sh          # TIDL_TOOLS_PATH'i ayarlar
  python3 training/tidl_derle.py --kalibrasyon <egitim_goruntuleri_klasoru>

Ayarlar (TI'ın yolox_tiny_lite / od-8210 ayarları):
  - meta_arch_type 6 (TIDL YOLOX başı); NMS ve kutu çözümü model.prototxt'teki eşiklerle C7x'te yapılır
  - kalibrasyon: eğitim setinden 50 görüntü x 2 tur
  - 16 bit: ilk konvolüsyon ("1") ve 3 ölçeğin baş konvolüsyon çıkışları; geri kalan katmanlar 8 bit
Derlenmiş dosyalar SDK 11.0'a bağlıdır; kart üzerinde derleme yapılmaz.
"""
import argparse
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import onnx
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from qr_model import letterbox  # noqa: E402  (kartla aynı ön işleme)

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
BITS16_LAYERS = "1, 166, 167, 168, 179, 180, 181, 192, 193, 194"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kalibrasyon", required=True, type=Path, help="eğitim görüntüleri klasörü (test seti değil)")
    p.add_argument("--n", type=int, default=50, help="kalibrasyon görüntü sayısı")
    p.add_argument("--tur", type=int, default=2, help="kalibrasyon tur sayısı")
    p.add_argument("--cikti", type=Path, default=MODEL_DIR / "artifacts")
    a = p.parse_args()

    tools = os.environ.get("TIDL_TOOLS_PATH")
    if not tools:
        sys.exit("TIDL_TOOLS_PATH yok: container içinde önce `export SOC=am67a && source ./setup.sh`")
    images = sorted(q for q in a.kalibrasyon.iterdir() if q.suffix.lower() in (".jpg", ".jpeg", ".png"))
    random.Random(0).shuffle(images)
    images = images[:a.n]
    if not images:
        sys.exit(f"{a.kalibrasyon} içinde görüntü yok")

    shutil.rmtree(a.cikti, ignore_errors=True)
    a.cikti.mkdir(parents=True)
    model = MODEL_DIR / "model.onnx"
    # TIDL her katmanın boyutunu dosyada görmek ister
    onnx.shape_inference.infer_shapes_path(str(model), str(model))

    opts = {
        "tidl_tools_path": tools,
        "artifacts_folder": str(a.cikti),
        "tensor_bits": 8,
        "accuracy_level": 1,
        "debug_level": 0,
        "advanced_options:calibration_frames": len(images),
        "advanced_options:calibration_iterations": a.tur,
        "advanced_options:output_feature_16bit_names_list": BITS16_LAYERS,
        "object_detection:meta_arch_type": 6,
        "object_detection:meta_layers_names_list": str(MODEL_DIR / "model.prototxt"),
    }
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(str(model), sess_options=so,
                                providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                provider_options=[opts, {}])
    inp = sess.get_inputs()[0].name
    for img in images:
        x, _ = letterbox(cv2.imread(str(img)))
        sess.run(None, {inp: x})

    files = sorted(f.name for f in a.cikti.iterdir())
    if not any(f.endswith(".bin") for f in files):
        sys.exit(f"HATA: TIDL dosyaları (.bin) oluşmadı: {files}")
    shutil.rmtree(a.cikti / "tempDir", ignore_errors=True)
    print("tamam:", sorted(f.name for f in a.cikti.iterdir()))


if __name__ == "__main__":
    main()
