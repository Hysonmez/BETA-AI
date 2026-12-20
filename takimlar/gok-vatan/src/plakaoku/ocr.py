from pathlib import Path

import cv2
import numpy as np

from plakaoku.plates import normalizeTr
from plakaoku.runtime import modelInfo, openSession


def ocrBlob(roi, height, width):
    if roi.ndim == 2: roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
    rgb = cv2.cvtColor(cv2.resize(roi, (width, height), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def softmax(logits):
    a = np.asarray(logits, dtype=np.float32)
    e = np.exp(a - a.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def decodePlateProbs(probs, alphabet, pad):
    p = np.asarray(probs, dtype=np.float32).reshape(-1, len(alphabet))
    idx = p.argmax(1)
    return "".join(alphabet[i] for i in idx).rstrip(pad), float(p.max(1).mean())


def plateRect(box, pad, width, height):
    x1, y1, x2, y2 = (int(v) for v in box[:4])
    bw, bh = x2 - x1, y2 - y1
    if bw <= 4 or bh <= 4: return None
    px, py = max(2, int(bw * pad)), max(2, int(bh * pad))
    return max(0, x1 - px), max(0, y1 - py), min(width, x2 + px), min(height, y2 + py)


def cropPlate(frame, box, pad):
    rect = plateRect(box, pad, frame.shape[1], frame.shape[0])
    if rect is None: return None
    roi = frame[rect[1]:rect[3], rect[0]:rect[2]]
    return roi if roi.size else None


def upscaleIfSmall(roi, minW, factor):
    if roi.ndim == 2: roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
    return cv2.resize(roi, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC) if roi.shape[1] < minW else roi


class PlateReader:
    def __init__(self, folder, engine="auto", core=1, threads=4, minRoiW=80, upscale=1.5, strictTr=True, maxFixes=0):
        folder = Path(folder)
        info = modelInfo(folder)
        if info.get("kind") != "ocr" or info.get("layout") != "NCHW" or not info.get("uint8"): raise RuntimeError(f"{folder}: OCR hazırlık çıktısı değil")
        self.alphabet, self.pad, (self.height, self.width) = info["alphabet"], info["pad"], info["size"]
        self.logits = info.get("output") == "logits"
        self.sess, self.backend = openSession(folder, engine, core, threads)
        self.inName = self.sess.get_inputs()[0].name
        self.minRoiW, self.upscale, self.strictTr, self.maxFixes, self.core = minRoiW, upscale, strictTr, maxFixes, core
        self.label = f"{'C7x' + str(core) if self.backend == 'tidl' else 'CPU'} {self.width}x{self.height}"
        self.probs(np.zeros((self.height, self.width, 3), np.uint8))

    def probs(self, roi):
        out = self.sess.run(None, {self.inName: ocrBlob(roi, self.height, self.width)})[0]
        return softmax(out) if self.logits else np.asarray(out)

    def readRaw(self, roi):
        return decodePlateProbs(self.probs(upscaleIfSmall(roi, self.minRoiW, self.upscale)), self.alphabet, self.pad)

    def read(self, roi):
        raw, conf = self.readRaw(roi)
        plate, plateConf = normalizeTr(raw, conf, self.strictTr, self.maxFixes)
        return raw, plate, plateConf

    def close(self):
        self.sess = None
