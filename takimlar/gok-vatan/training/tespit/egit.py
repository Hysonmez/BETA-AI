import argparse
import sys
from pathlib import Path

import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.modules import conv

stages = {"temel": {"epochs": 120, "patience": 30, "lr0": 0.005, "warmup_epochs": 3.0, "close_mosaic": 15, "scale": 0.6},
          "ince": {"epochs": 50, "patience": 25, "lr0": 0.002, "warmup_epochs": 1, "close_mosaic": 10, "scale": 0.7}}


def checkRelu(trainer):
    acts = {type(m.act).__name__ for m in trainer.model.modules() if isinstance(m, conv.Conv)}
    print("eğitilen model aktivasyonları:", acts, flush=True)
    if "SiLU" in acts: raise SystemExit("aktivasyon SiLU: 8 bit TIDL'de C7x kilitleniyor, eğitim durduruldu")


def main(argv=None):
    parser = argparse.ArgumentParser(description="ReLU aktivasyonlu YOLOv8n plaka dedektörünü eğitir. 'temel' aşama mimariyi ReLU ile kurup öğretmen ağırlıklarından "
                                                 "başlar (120 epok); 'ince' aşama temel aşamanın en iyi ağırlığından sürer (ek İHA kareleriyle, 50 epok)")
    parser.add_argument("asama", choices=sorted(stages))
    parser.add_argument("--veri", required=True, help="hazirla.py çıktısındaki data.yaml")
    parser.add_argument("--baslangic", required=True, help="temel: öğretmen ağırlığı (.pt); ince: temel aşamanın best.pt dosyası")
    parser.add_argument("--calisma", default="calisma", help="eğitim çıktı klasörü")
    parser.add_argument("--epok", type=int, default=0, help="epok sayısı (0 = aşama varsayılanı)")
    parser.add_argument("--aygit", default="0", help="eğitim aygıtı (GPU numarası ya da cpu)")
    args = parser.parse_args(argv)
    conv.Conv.default_act = nn.ReLU()
    stage = dict(stages[args.asama])
    if args.epok: stage["epochs"] = args.epok
    model = YOLO("yolov8n.yaml").load(args.baslangic) if args.asama == "temel" else YOLO(args.baslangic)
    model.add_callback("on_train_start", checkRelu)
    model.train(data=args.veri, imgsz=640, batch=48, workers=6, device=args.aygit, project=str(Path(args.calisma).resolve()), name=args.asama, exist_ok=True,
                cos_lr=True, seed=7, degrees=3.0, fliplr=0.0, hsv_v=0.5, hsv_s=0.6, cache=False, plots=False, **stage)
    return 0


if __name__ == "__main__":
    sys.exit(main())
