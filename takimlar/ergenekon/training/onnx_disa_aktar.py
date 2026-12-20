#!/usr/bin/env python3
"""vehicleType.pt (YOLO26m, 7 sınıf) modelini O1 için ONNX'e aktarır.

Bilgisayarda (x86_64) Ultralytics ortamında çalışır; kartta çalışmaz.

  python training/onnx_disa_aktar.py --pt vehicleType.pt --cikti model/arac_tipi_yolo26m_640.onnx

Çıktı statik boyutludur (1x3x640x640, opset 17): TIDL derleyicisi dinamik boyut kabul etmez.
YOLO26'nın NMS gerektirmeyen (end-to-end) başlığı korunur; çıktı (1, 300, 6) biçimindedir:
[x1, y1, x2, y2, skor, sınıf], koordinatlar 640x640 letterbox görüntüsüne göredir.
"""
import argparse
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pt", required=True, help="Ultralytics .pt ağırlık dosyası")
    ap.add_argument("--cikti", required=True, help="Yazılacak .onnx dosyası")
    ap.add_argument("--imgsz", type=int, default=640, help="Giriş boyutu (kare)")
    ap.add_argument("--opset", type=int, default=17, help="ONNX opset (TIDL 11.0 ONNX Runtime 1.15: <= 19)")
    a = ap.parse_args()

    from ultralytics import YOLO  # Ultralytics yalnızca bilgisayarda gerekir

    model = YOLO(a.pt)
    print("sınıflar:", model.names)
    gecici = model.export(format="onnx", imgsz=a.imgsz, opset=a.opset, simplify=True,
                          dynamic=False, batch=1, half=False)
    hedef = Path(a.cikti)
    hedef.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(gecici, hedef)
    print("yazıldı:", hedef)


if __name__ == "__main__":
    main()
