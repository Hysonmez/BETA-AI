import argparse
import collections
import shutil
import sys
from pathlib import Path

import onnx
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.modules import conv


def main(argv=None):
    parser = argparse.ArgumentParser(description="Eğitilmiş ağırlığı ONNX'e (opset 11, 640x640, sadeleştirilmiş) aktarır ve grafikte SiLU kalmadığını denetler; "
                                                 "çıktı training/tidl/tidlPrep.py'nin girdisidir")
    parser.add_argument("agirlik", help="eğitilmiş ağırlık (.pt)")
    parser.add_argument("cikti", help="ONNX dosyasının yazılacağı yol (ör. model/kaynak/tespit/plaka_relu_yolov8n.onnx)")
    args = parser.parse_args(argv)
    conv.Conv.default_act = nn.ReLU()
    exported = YOLO(args.agirlik).export(format="onnx", opset=11, imgsz=640, simplify=True)
    ops = collections.Counter(n.op_type for n in onnx.load(exported).graph.node)
    print("işlem sayımı:", dict(ops), flush=True)
    if not ops["Relu"] or ops["Sigmoid"] > 3: raise SystemExit("grafikte SiLU (Sigmoid + Mul) var: model ReLU ile eğitilmemiş")
    Path(args.cikti).parent.mkdir(parents=True, exist_ok=True)
    shutil.move(exported, args.cikti)
    print("yazıldı:", args.cikti)
    return 0


if __name__ == "__main__":
    sys.exit(main())
