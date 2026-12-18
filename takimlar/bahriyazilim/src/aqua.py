"""AQUA: RGB8 image -> water boundary candidates -> calibrated level and trend."""
from collections import deque
from pathlib import Path
import math
from statistics import median
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
H, W = 192, 160
# Candidate is the first row of water. Ignore the two margins of the tank.
ROWS = np.arange(8, H - 8)


def features(rgb):
    """Horizontal transition across 10 strips, with a narrow and a wider context."""
    h, w, c = rgb.shape
    if h < 64 or w < 64 or c != 3:
        raise ValueError('Ölçüm alanı çok küçük. Kabı kadrajda büyüt.')
    y = ((np.arange(H)+.5)*h/H).astype(int)
    x = ((np.arange(W)+.5)*w/W).astype(int)
    a = rgb[y[:, None], x].astype(np.float32).reshape(H, 10, W//10, 3).mean(axis=2)
    v = np.concatenate((np.zeros_like(a[:1]), a.cumsum(axis=0)))
    b = ROWS
    narrow = (2*v[b]-v[b-3]-v[b+3])/3
    broad = (v[b-2]-v[b-8]-v[b+8]+v[b+2])/6
    d = np.abs(narrow).mean(axis=2)
    e = np.abs(broad).mean(axis=2)
    f = (np.median(d, axis=1), np.median(e, axis=1),
         (d >= 5).mean(axis=1), (e >= 6).mean(axis=1),
         np.abs(narrow.mean(axis=1)).mean(axis=1),
         np.abs(broad.mean(axis=1)).mean(axis=1),
         d.std(axis=1), e.std(axis=1),
         (broad[:,:,0]-broad[:,:,2]).mean(axis=1))
    return np.stack(f, axis=1).astype(np.float32)


class Legacy:
    mode='lr'
    ms=0.
    def __init__(self):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        self.net = ort.InferenceSession(str(ROOT/'model/su.onnx'), opt,
                                        providers=['CPUExecutionProvider'])

    def measure(self, rgb, span):
        if not math.isfinite(span) or not 0 < span <= 200:
            raise ValueError('Geçersiz cetvel aralığı')
        f = features(rgb)
        p = self.net.run(None, {'x': f})[0].ravel()
        # Sigmoid can saturate across several rows. Prefer the strongest narrow edge
        # among high scoring rows, and require horizontal support in half the strips.
        p[f[:,2] < .5] = 0.
        j = int((p * (1 + .22 * f[:,0] / (f[:,0]+20))).argmax())
        peak = float(p[j])
        rival = float(p[np.abs(ROWS-ROWS[j]) > 12].max())
        score = round(peak, 4)
        if peak < .60 or f[j, 2] < .5:
            return None, score, 'Su çizgisi seçilemiyor'
        if rival >= .65 and peak-rival < .18:
            return None, score, 'Birden çok çizgi görünüyor'
        return float((1-ROWS[j]/H)*span), score, ''



from gecis import TransitionCNN
from takip import Tracker
import os

class Edge:
    mode='edge'
    ms=0.
    def measure(self,rgb,span):
        a=features(rgb)[:,0]
        j=int(a.argmax())
        if a[j]<5:return None,0.,'Zayıf kenar'
        return float((1-ROWS[j]/H)*span),0.,''


def Detector(mode=None):
    mode=mode or os.getenv('AQUA_MOTOR','cpu')
    if mode=='edge':return Edge()
    return Legacy() if mode=='lr' else TransitionCNN(mode)
