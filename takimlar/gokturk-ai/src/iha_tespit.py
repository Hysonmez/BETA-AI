"""GEM SWARM — İHA tespiti (YOLOv8n, ONNX). Yalnızca numpy + onnxruntime + Pillow gerekir.

Kullanım:  python infer_detect.py model.onnx resim.jpg [conf]
Çıktı:     her tespit için x0 y0 x1 y1 güven (piksel, orijinal görüntü koordinatı)

Gemstone'a taşırken: giriş 1x3x640x640 float32 (RGB, 0-1, letterbox gri 114 dolgu),
çıkış 1x5x8400 (cx, cy, w, h, skor) — tek sınıf: iha.
"""
import sys
import numpy as np
from PIL import Image
import onnxruntime as ort

def letterbox(im, size=640):
    w, h = im.size; r = min(size / w, size / h); nw, nh = int(round(w * r)), int(round(h * r))
    canvas = Image.new("RGB", (size, size), (114, 114, 114)); px, py = (size - nw) // 2, (size - nh) // 2
    canvas.paste(im.resize((nw, nh), Image.BILINEAR), (px, py))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return x, r, px, py

def nms(boxes, scores, thr=0.5):
    order = scores.argsort()[::-1]; keep = []
    while order.size:
        i = order[0]; keep.append(i)
        xx0 = np.maximum(boxes[i, 0], boxes[order[1:], 0]); yy0 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx1 = np.minimum(boxes[i, 2], boxes[order[1:], 2]); yy1 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        a = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        order = order[1:][inter / (a[i] + a[order[1:]] - inter + 1e-9) < thr]
    return keep

def detect(sess, im, conf=0.3):
    x, r, px, py = letterbox(im)
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]      # (5, 8400)
    cx, cy, w, h, s = out; m = s >= conf
    b = np.stack([cx[m] - w[m] / 2, cy[m] - h[m] / 2, cx[m] + w[m] / 2, cy[m] + h[m] / 2], 1)
    b[:, [0, 2]] = (b[:, [0, 2]] - px) / r; b[:, [1, 3]] = (b[:, [1, 3]] - py) / r
    k = nms(b, s[m]) if len(b) else []
    return [(*b[i].round(1).tolist(), round(float(s[m][i]), 3)) for i in k]

if __name__ == "__main__":
    sess = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
    conf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
    for d in detect(sess, Image.open(sys.argv[2]).convert("RGB"), conf):
        print("iha", *d)
