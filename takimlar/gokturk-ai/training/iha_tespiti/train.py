"""YOLOv8n — GEM SWARM sanal dünya İHA tespiti (tek sınıf: iha). CPU eğitimi."""
import sys, torch
torch.set_num_threads(2)
from pathlib import Path
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 25
FRACTION = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
NAME = sys.argv[3] if len(sys.argv) > 3 else "iha_v1"

m = YOLO("yolov8n.pt")   # COCO ön-eğitimli ağırlık (Ultralytics, AGPL-3.0)
m.train(data=str(HERE / "dataset" / "data.yaml"), epochs=EPOCHS, imgsz=640, batch=16, device="cpu", workers=1,
        fraction=FRACTION, project=str(HERE / "runs"), name=NAME, exist_ok=True,
        patience=6, close_mosaic=2, cache=False, scale=0.3, translate=0.08, mosaic=1.0, fliplr=0.5, degrees=0.0,
        hsv_h=0.01, hsv_s=0.5, hsv_v=0.35, plots=False, seed=0, deterministic=False, verbose=True)
