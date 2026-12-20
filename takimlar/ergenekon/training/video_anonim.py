"""Demo videosunun girdisindeki plakaları (YOLOv11 plaka sezicisi) ve yüzleri (YuNet) bulanıklaştırıp sessiz bir
kopya yazar. Yalnızca bilgisayarda, demo videosunu hazırlarken kullanıldı (Ultralytics gerekir; kartta çalışmaz).
Kullanım: python video_anonim.py <girdi.mp4> <cikti.mp4> <license-plate-finetune-v1s.pt> <face_detection_yunet_2023mar.onnx>
"""
import sys

import cv2
from ultralytics import YOLO

girdi, cikti, plaka_pt, yunet = sys.argv[1:5]
plaka = YOLO(plaka_pt)
cap = cv2.VideoCapture(girdi)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
w, h = int(cap.get(3)), int(cap.get(4))
yaz = cv2.VideoWriter(cikti, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
yuz = cv2.FaceDetectorYN.create(yunet, "", (w, h), 0.6)


def bulanik(kare, x1, y1, x2, y2, px, py):
    bw, bh = x2 - x1, y2 - y1
    x1, y1 = max(0, int(x1 - px * bw)), max(0, int(y1 - py * bh))
    x2, y2 = min(w, int(x2 + px * bw)), min(h, int(y2 + py * bh))
    if x2 > x1 and y2 > y1:
        kare[y1:y2, x1:x2] = cv2.GaussianBlur(kare[y1:y2, x1:x2], (0, 0), max(3, (x2 - x1) / 4))


n = p_say = y_say = 0
while True:
    ok, kare = cap.read()
    if not ok:
        break
    n += 1
    for b in plaka.predict(kare, conf=0.30, imgsz=960, verbose=False)[0].boxes.xyxy.cpu().numpy():
        bw, bh = b[2] - b[0], b[3] - b[1]
        # plaka boyutu ve oranı dışındaki (gece görüntüsünde çıkan büyük, yanlış) kutuları atla
        if bw > 0.25 * w or bh > 0.12 * h or not 1.3 <= bw / max(bh, 1) <= 7:
            continue
        bulanik(kare, *b, 0.15, 0.30)
        p_say += 1
    _, yuzler = yuz.detect(kare)
    for f in (yuzler if yuzler is not None else []):
        x, y, fw, fh = f[:4]
        if fw > 0.15 * w:
            continue
        bulanik(kare, x, y, x + fw, y + fh, 0.25, 0.25)
        y_say += 1
    yaz.write(kare)
yaz.release()
print(f"{n} kare; {p_say} plaka ve {y_say} yüz bölgesi bulanıklaştırıldı -> {cikti}")
