"""Kamera yoklaması. Kayıt yoksa kare uydurmaz.

    py -3 src/vision/kamera_durum.py
"""

import json
import os
import sys

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("OPENCV_VIDEOIO_DEBUG", "0")


def sessiz_kamera():
    try:
        import cv2 as cv
    except ImportError:
        return
    try:
        seviye = getattr(cv.utils.logging, "LOG_LEVEL_SILENT", 0)
        cv.utils.logging.setLogLevel(seviye)
    except Exception:
        pass


def kamera_durumu(indeks=0):
    try:
        import cv2 as cv
    except ImportError:
        return {"bagli": False, "neden": "opencv_yok", "kayit": None, "demo": False, "o1_olcumu": False}
    sessiz_kamera()
    cap = cv.VideoCapture(indeks)
    try:
        acik = bool(cap.isOpened())
    finally:
        cap.release()
    return {
        "bagli": acik,
        "neden": None if acik else "kamera_yok",
        "kayit": None,
        "demo": False,
        "o1_olcumu": False,
    }


def main():
    print(json.dumps(kamera_durumu(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
