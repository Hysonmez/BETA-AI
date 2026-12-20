"""Tespit sureci. ucus.py baslatir; stdin'den JPEG alir, sonucu satir satir dondurur.
Ayri surec oldugu icin burada bir cokme kaydi durdurmaz."""
import json
import os
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# TIDL kutuphanesi stdout'a yazar; protokol kanalini ayirip stdout'u stderr'e yonlendir.
kanal = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)

import cv2
import numpy as np
from model_calistir import Model

ayar = json.loads(sys.argv[1])
YARIM = ayar.get("yarim_ac", True)  # JPEG'i yarim boyda ac: model zaten 640 genislik ister
izleyen = 0
bekleyen, yeni = None, threading.Condition()            # tespit -> sikistirici
yayin_jpeg, yayin_hazir = None, threading.Condition()   # sikistirici -> izleyenler


class Yayin(BaseHTTPRequestHandler):
    def do_GET(self):
        global izleyen
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=k")
        self.end_headers()
        izleyen += 1
        try:
            while True:
                with yayin_hazir:
                    yayin_hazir.wait()
                    j = yayin_jpeg
                self.wfile.write(b"--k\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j) + j + b"\r\n")
        except OSError:
            pass
        finally:
            izleyen -= 1

    def log_message(self, *a):
        pass


def ciz(kare, kutular, yazi):
    for x1, y1, x2, y2, p in kutular:
        cv2.rectangle(kare, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        cv2.putText(kare, "IHA %.2f" % p, (int(x1), max(15, int(y1) - 6)), 0, 0.6, (0, 0, 255), 2)
    cv2.putText(kare, yazi, (10, 28), 0, 0.8, (0, 255, 0), 2)


def sikistir():
    """Cizim ve JPEG sikistirma ayri is parcaciginda: tespit bunu beklemez."""
    global bekleyen, yayin_jpeg
    while True:
        with yeni:
            while bekleyen is None:
                yeni.wait()
            (kare, kutular, yazi), bekleyen = bekleyen, None
        o = 640 / kare.shape[1]  # kutular karenin kendi piksellerinde
        if o != 1:
            kare = cv2.resize(kare, (640, round(kare.shape[0] * o)), interpolation=cv2.INTER_AREA)
            kutular = [[v * o for v in b[:4]] + [b[4]] for b in kutular]
        ciz(kare, kutular, yazi)
        ok, j = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, ayar["yayin_kalite"]])
        with yayin_hazir:
            yayin_jpeg = j.tobytes()
            yayin_hazir.notify_all()


def oku(n):
    b = sys.stdin.buffer.read(n)
    if len(b) < n:
        sys.exit(0)
    return b


def ana():
    global bekleyen
    cv2.setNumThreads(2)
    model = Model(ayar["model"], ayar["artifacts"])
    if ayar["yayin_port"]:
        srv = ThreadingHTTPServer(("0.0.0.0", ayar["yayin_port"]), Yayin)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        threading.Thread(target=sikistir, daemon=True).start()
    kanal.write(json.dumps({"hazir": model.donanim, "giris": [model.h, model.w], "yarim_ac": YARIM}) + "\n")
    son_yayin, fps, onceki = 0.0, 0.0, time.monotonic()
    while True:
        no, boy = struct.unpack("<II", oku(8))
        kare = cv2.imdecode(np.frombuffer(oku(boy), np.uint8), cv2.IMREAD_REDUCED_COLOR_2 if YARIM else cv2.IMREAD_COLOR)
        if kare is None:
            kanal.write(json.dumps({"kare": no, "bozuk": 1}) + "\n")
            continue
        t = time.monotonic()
        kk = model.bul(kare, ayar["esik"])  # karenin kendi piksellerinde
        # tespit.jsonl her zaman kayittaki (tam boy) piksellerde
        kutular = [[round(v * 2, 1) for v in b[:4]] + [b[4]] for b in kk] if YARIM else kk
        simdi = time.monotonic()
        fps = 0.9 * fps + 0.1 / max(simdi - onceki, 1e-3)
        onceki = simdi
        kanal.write(json.dumps({"kare": no, "ms": round((simdi - t) * 1000, 1), "kutular": kutular}) + "\n")
        # Yayin: izleyen varsa, hiz siniri icinde ve kart asiri yuklu degilse
        yuk = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0
        if izleyen and simdi - son_yayin >= 1 / ayar["yayin_fps"] and yuk < ayar["yayin_yuk_siniri"]:
            son_yayin = simdi
            with yeni:
                bekleyen = (kare, kk, "%.1f fps %s" % (fps, model.donanim))
                yeni.notify()


if __name__ == "__main__":
    ana()
