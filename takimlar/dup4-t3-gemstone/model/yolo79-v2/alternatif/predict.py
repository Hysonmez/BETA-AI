import sys
from pathlib import Path
from ultralytics import YOLO
if len(sys.argv)<2:raise SystemExit("python predict.py fotograf.jpg")
YOLO(str(Path(__file__).with_name('best.onnx')),task='detect').predict(sys.argv[1],imgsz=416,rect=False,conf=0.60,iou=.5,save=True,device='cpu')
