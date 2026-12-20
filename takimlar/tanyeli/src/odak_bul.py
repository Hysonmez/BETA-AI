"""En net odagi bulur ve ayar.json'a yazar. Kamerayi 30-50 m uzakta, detayli bir seye (bina, agac) sabit tutun.
Kullanim: sudo python3 odak_bul.py"""
import json
import os
import subprocess
import threading
import time

import cv2
import numpy as np

import ucus

ayar = ucus.ayar_oku()
cihaz = ucus.kamera_bekle(ayar["kamera"])
ucus.v4l2(cihaz, "-c", "focus_automatic_continuous=0")
ff = subprocess.Popen([*ayar["ffmpeg"], "-loglevel", "error", "-nostdin", "-f", "v4l2", "-input_format", "mjpeg",
                       "-video_size", "%dx%d" % (ayar["genislik"], ayar["yukseklik"]), "-framerate", "30",
                       "-i", cihaz, "-c", "copy", "-f", "mjpeg", "pipe:1"], stdout=subprocess.PIPE)
son = {"j": None, "n": 0}


def okuyucu():
    for j in ucus.jpegler(ff.stdout):
        son["j"], son["n"] = j, son["n"] + 1


threading.Thread(target=okuyucu, daemon=True).start()


def netlik(odak):
    ucus.v4l2(cihaz, "-c", "focus_absolute=%d" % odak)
    time.sleep(0.8)  # mercek otursun
    d = []
    for _ in range(5):
        n, son_bekle = son["n"], time.monotonic() + 3
        while son["n"] == n:
            if time.monotonic() > son_bekle:
                raise SystemExit("Kameradan goruntu gelmiyor. Kayit servisi calisiyor olabilir.")
            time.sleep(0.01)
        g = cv2.imdecode(np.frombuffer(son["j"], np.uint8), cv2.IMREAD_GRAYSCALE)
        h, w = g.shape
        d.append(cv2.Laplacian(g[h // 4:3 * h // 4, w // 4:3 * w // 4], cv2.CV_64F).var())
    s = float(np.median(d))
    print("odak %3d  netlik %8.1f" % (odak, s), flush=True)
    return s


try:
    kaba = {o: netlik(o) for o in range(0, 101, 10)}  # uzak nesne icin 100 ustu gereksiz
    en = max(kaba, key=kaba.get)
    kaba.update({o: netlik(o) for o in (en - 5, en + 5) if o >= 0})
    en = max(kaba, key=kaba.get)
finally:
    ff.terminate()

yol = os.path.join(ucus.BURASI, "ayar.json")
mevcut = {}
if os.path.exists(yol):
    with open(yol, encoding="utf-8") as f:
        mevcut = json.load(f)
mevcut["odak"] = en
with open(yol, "w", encoding="utf-8") as f:
    json.dump(mevcut, f, indent=2, ensure_ascii=False)
print("EN NET ODAK: %d  (ayar.json'a yazildi)" % en)
