"""Demo kayıt altyapısı. Kamera yoksa kare yazmaz.

    py -3 src/vision/demo_kayit.py
"""

import json
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vision.kamera_durum import kamera_durumu


def altyapi(indeks=0):
    durum = kamera_durumu(indeks)
    return {
        "bagli": durum["bagli"],
        "neden": durum["neden"],
        "kayit": None,
        "demo": False,
        "kare_yazildi": False,
        "o1_olcumu": False,
    }


def kaydet(hedef, indeks=0):
    """Açık kameradan tek PNG yazar. Kaynak yoksa dosya oluşturmaz."""
    durum = kamera_durumu(indeks)
    if not durum["bagli"]:
        raise RuntimeError("kamera_yok")
    from vision.capture import capture

    capture(indeks, hedef)
    return {"kayit": str(Path(hedef)), "demo": True, "o1_olcumu": False}


def demo_video(hedef, indeks=0, kare_sayisi=30):
    """Kamera açık değilse video yazmaz. Bu fonksiyon kendiliğinden çağrılmaz."""
    durum = kamera_durumu(indeks)
    if not durum["bagli"]:
        return {"yazildi": False, "neden": durum["neden"], "demo": False, "o1_olcumu": False}
    import cv2 as cv

    cap = cv.VideoCapture(indeks)
    try:
        if not cap.isOpened():
            return {"yazildi": False, "neden": "kamera_yok", "demo": False, "o1_olcumu": False}
        ok, kare = cap.read()
        if not ok:
            return {"yazildi": False, "neden": "kare_yok", "demo": False, "o1_olcumu": False}
        yukseklik, genislik = kare.shape[:2]
        writer = cv.VideoWriter(str(hedef), cv.VideoWriter_fourcc(*"MJPG"), 10, (genislik, yukseklik))
        if not writer.isOpened():
            return {"yazildi": False, "neden": "video_acilmadi", "demo": False, "o1_olcumu": False}
        yazilan = 0
        while ok and yazilan < kare_sayisi:
            writer.write(kare)
            yazilan += 1
            ok, kare = cap.read()
        writer.release()
    finally:
        cap.release()
    return {"yazildi": True, "kayit": str(hedef), "demo": True, "o1_olcumu": False, "kare": yazilan}


def main():
    print(json.dumps(altyapi(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.exit(main())
