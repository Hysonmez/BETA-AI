"""O1 canlı çıkarım gösterimi. V19 ONNX, ARM CPU. Montaj kararı üretmez."""

import platform
import random
import socket
import sys
import time
from pathlib import Path

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK / "src"))

import cv2 as cv
import onnxruntime as ort
from vision.runtime import detect, session

adet = int(sys.argv[1]) if len(sys.argv) > 1 else 12
print("Kart:", socket.gethostname(), "|", platform.machine(), "|", platform.platform())
print("ONNX Runtime", ort.__version__, "| saglayicilar:", ort.get_available_providers())
print("Model: model/v19_best.onnx (YOLO11n, 320x320) | calisan: CPUExecutionProvider, TIDL yok")
oturum = session(str(KOK / "model" / "v19_best.onnx"))

goruntuler = sorted((KOK / "kutu-test-seti" / "goruntuler").glob("*.*"))
random.seed(time.time())
secim = random.sample(goruntuler, min(adet, len(goruntuler)))
cikti = KOK / "demo_cikti"
cikti.mkdir(exist_ok=True)
TR = {"shaft": "mil", "bearing": "rulman", "washer": "pul", "circlip": "segman", "cover": "kapak"}
renk = {"mil": (255, 128, 0), "rulman": (0, 200, 255), "pul": (0, 255, 0), "segman": (255, 0, 255), "kapak": (0, 0, 255)}

sureler = []
for sira, yol in enumerate(secim, 1):
    img = cv.imread(str(yol))
    bas = time.perf_counter()
    tespitler = detect(oturum, img, threshold=0.5)
    ms = (time.perf_counter() - bas) * 1000
    for t in tespitler:
        t["name"] = TR.get(t["name"], t["name"])
    sureler.append(ms)
    ozet = ", ".join("{0} {1:.2f}".format(t["name"], t["confidence"]) for t in tespitler) or "tespit yok"
    print("[{0:02d}/{1}] {2:<28} {3:6.0f} ms | {4}".format(sira, len(secim), yol.name[:28], ms, ozet), flush=True)
    for t in tespitler:
        x1, y1, x2, y2 = [int(v) for v in t["bbox"]]
        cv.rectangle(img, (x1, y1), (x2, y2), renk.get(t["name"], (255, 255, 255)), 2)
        cv.putText(img, t["name"], (x1, max(12, y1 - 4)), cv.FONT_HERSHEY_SIMPLEX, 0.5, renk.get(t["name"], (255, 255, 255)), 1)
    cv.imwrite(str(cikti / yol.name), img)

print("Bitti: {0} kare, O1 ARM CPU. Kutulu kareler: {1}".format(len(secim), cikti))
