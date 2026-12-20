#!/usr/bin/env python3
"""Tek görüntüyle deneme çıkarımı: model C7x'te (TIDL) yükleniyor ve yanıt veriyor mu?

../kurulum.sh ve ../degerlendir.sh bu betiği `timeout` ile çağırır. C7x'lerden birinin yazılımı açılışta
hazır olmazsa TIDL oturumu sonsuza kadar bekleyebilir; süre sınırı bunu açık bir hataya çevirir.
Root olarak, /opt/t3-edgeai-env yüklüyken çalıştırılır.
"""
import argparse
import sys
from pathlib import Path

import cv2
import onnxruntime as ort

from qr_model import Detector


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-seti", required=True, type=Path)
    p.add_argument("--qr-bulmali", action="store_true",
                   help="ilk görüntüde 0,5 güvenle en az bir QR bulunmazsa hata ver")
    a = p.parse_args()

    if "TIDLExecutionProvider" not in ort.get_available_providers():
        sys.exit("HATA: onnxruntime'da TIDLExecutionProvider yok (/opt/t3-edgeai-env yüklü değil)")
    images = sorted((a.test_seti / "goruntuler").glob("*.jpg"))
    if not images:
        sys.exit(f"HATA: {a.test_seti}/goruntuler/ boş")
    bgr = cv2.imread(str(images[0]))
    if bgr is None:
        sys.exit(f"HATA: okunamadı: {images[0]}")

    boxes, scores = Detector()(bgr, 0.5)
    print(f"  deneme çıkarımı {images[0].name}: {len(boxes)} QR (skor {', '.join(f'{s:.2f}' for s in scores)})")
    if a.qr_bulmali and len(boxes) == 0:
        sys.exit("HATA: deneme görüntüsünde QR bulunamadı: model/artifacts/ bu ortamla uyumsuz olabilir")


if __name__ == "__main__":
    main()
