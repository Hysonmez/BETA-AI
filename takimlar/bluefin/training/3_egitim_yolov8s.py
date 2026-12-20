"""Google Colab (GPU) üzerinde YOLOv8s eğitimi ve ONNX dışa aktarımı.

Colab'da önce:  !pip install ultralytics
Veri seti:      yolo_sentetik_veriseti.zip dosyasını Drive'a yükleyip açın (data.yaml içindeki
                `path` değerini Colab yoluna göre düzeltin).
Çalıştırma:     !python 3_egitim_yolov8s.py --data /content/yolo_sentetik_veriseti/data.yaml
Çıktı:          runs/detect/bluefin/weights/best.pt ve best.onnx (opset=12, 640x640)
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    model = YOLO("yolov8s.pt")  # COCO ön eğitimli ağırlıklarla ince ayar
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=640,
        batch=args.batch,
        name="bluefin",
        patience=30,
    )

    best = YOLO("runs/detect/bluefin/weights/best.pt")
    # Sabit girdi, sadeleştirilmiş graf, opset 12: TIDL derleyicisi ile uyumluluk için
    best.export(format="onnx", imgsz=640, opset=12, simplify=True, dynamic=False)


if __name__ == "__main__":
    main()
