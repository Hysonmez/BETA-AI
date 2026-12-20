"""Modelin kartta saniyede kac kare isledigini olcer. Kullanim: python3 olc.py [video.mkv]"""
import sys
import time

import cv2
import numpy as np

import ucus
from model_calistir import Model

a = ucus.ayar_oku()
m = Model(a["model"], a["artifacts"])
v = cv2.VideoCapture(sys.argv[1]) if len(sys.argv) > 1 else None
sure, bulunan = [], 0
for i in range(60):
    ok, k = v.read() if v else (True, np.random.randint(0, 255, (720, 1280, 3), np.uint8))
    if not ok:
        break
    t = time.perf_counter()
    bulunan += bool(m.bul(k, a["esik"]))
    sure.append(time.perf_counter() - t)
    if sum(sure) > 60:
        break
if not sure:
    raise SystemExit("video okunamadi")
s = sure[3:] or sure
print("%s | giris %dx%d | %.1f ms | %.1f fps | %d/%d karede IHA" % (
    m.donanim, m.w, m.h, np.mean(s) * 1000, 1 / np.mean(s), bulunan, len(sure)))
