import math
from pathlib import Path

import cv2
import numpy as np

from plakaoku.runtime import modelInfo, openSession

dflBins = np.arange(16, dtype=np.float32)[None, :, None]
strides = (8, 16, 32)
fewLimit = 48


def letterGeometry(oh, ow, height, width):
    ratio = min(height / oh, width / ow)
    nw, nh = int(ow * ratio), int(oh * ratio)
    return ratio, nw, nh, (width - nw) // 2, (height - nh) // 2


def letterbox(frame, height, width):
    ratio, nw, nh, padX, padY = letterGeometry(*frame.shape[:2], height, width)
    padded = np.full((height, width, 3), 114, dtype=np.uint8)
    padded[padY:padY + nh, padX:padX + nw] = cv2.resize(frame, (nw, nh))
    return padded, (ratio, padX, padY)


def unletter(x1, y1, x2, y2, letter, frameW, frameH):
    ratio, padX, padY = letter
    return (np.clip((x1 - padX) / ratio, 0, frameW), np.clip((y1 - padY) / ratio, 0, frameH),
            np.clip((x2 - padX) / ratio, 0, frameW), np.clip((y2 - padY) / ratio, 0, frameH))


def nmsKeep(x1, y1, x2, y2, confs, thresh):
    if len(confs) == 1: return [0]
    areas = (x2 - x1) * (y2 - y1)
    order, keep = confs.argsort()[::-1], []
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(i)
        inter = (np.maximum(0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
                 * np.maximum(0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])))
        order = rest[inter / (areas[i] + areas[rest] - inter + 1e-6) <= thresh]
    return keep


def headsValid(outs, height, width):
    grids = [(height // s, width // s) for s in strides]
    return (len(outs) == 6 and all(o.ndim == 4 for o in outs) and [tuple(o.shape[2:]) for o in outs[:3]] == grids
            and [tuple(o.shape[2:]) for o in outs[3:]] == grids and all(o.shape[1] == 64 for o in outs[3:]))


def boxIou(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6)


def decodeFew(heads, inputHeight, letter, frameW, frameH, nms):
    ratio, padX, padY = letter
    columns = [np.take(box.reshape(64, h * w), idx, axis=1) for _, box, idx, h, w in heads]
    d = (columns[0] if len(columns) == 1 else np.concatenate(columns, axis=1)).reshape(4, 16, -1)
    p = np.exp(d - d.max(1, keepdims=True))
    left, top, right, bottom = ((p * dflBins).sum(1) / p.sum(1)).tolist()
    rows, k = [], 0
    for best, _, idx, h, w in heads:
        stride = inputHeight / h
        for cell, score in zip(idx.tolist(), best[idx].tolist()):
            ax, ay = cell % w + 0.5, cell // w + 0.5
            rows.append([min(max(((ax - left[k]) * stride - padX) / ratio, 0.0), frameW), min(max(((ay - top[k]) * stride - padY) / ratio, 0.0), frameH),
                         min(max(((ax + right[k]) * stride - padX) / ratio, 0.0), frameW), min(max(((ay + bottom[k]) * stride - padY) / ratio, 0.0), frameH),
                         1.0 / (1.0 + math.exp(-score))])
            k += 1
    rows.sort(key=lambda r: -r[4])
    keep = []
    for row in rows:
        if all(boxIou(row, kept) <= nms for kept in keep): keep.append(row)
    return keep


def decodeHeads(outs, inputHeight, letter, frameW, frameH, conf, nms, fast=False):
    floor, heads = math.log(conf / max(1.0 - conf, 1e-9)), []
    for cls, box in zip(outs[:3], outs[3:]):
        cls, box = np.asarray(cls, dtype=np.float32)[0], np.asarray(box, dtype=np.float32)[0]
        h, w = cls.shape[1:]
        best = cls.reshape(cls.shape[0], -1).max(0)
        idx = np.flatnonzero(best >= floor)
        if len(idx): heads.append((best, box, idx, h, w))
    if not heads: return []
    if fast and sum(len(head[2]) for head in heads) <= fewLimit: return decodeFew(heads, inputHeight, letter, frameW, frameH, nms)
    rows = []
    for best, box, idx, h, w in heads:
        d = box.reshape(4, 16, h * w)[:, :, idx]
        p = np.exp(d - d.max(1, keepdims=True))
        dist = (p * dflBins).sum(1) / p.sum(1)
        stride, ax, ay = inputHeight / h, idx % w + 0.5, idx // w + 0.5
        rows.append(np.stack([(ax - dist[0]) * stride, (ay - dist[1]) * stride, (ax + dist[2]) * stride, (ay + dist[3]) * stride,
                              1.0 / (1.0 + np.exp(-best[idx]))], 1))
    d = np.concatenate(rows)
    x1, y1, x2, y2 = unletter(d[:, 0], d[:, 1], d[:, 2], d[:, 3], letter, frameW, frameH)
    return [[float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]), float(d[i, 4])] for i in nmsKeep(x1, y1, x2, y2, d[:, 4], nms)]


class GeometryGate:
    def __init__(self, minAspect=1.3, maxAspect=8.5, minW=14.0, minH=7.0, maxWFrac=0.85):
        self.minAspect, self.maxAspect, self.minW, self.minH, self.maxWFrac = minAspect, maxAspect, minW, minH, maxWFrac

    def ok(self, box, frameW):
        w, h = box[2] - box[0], box[3] - box[1]
        if w < self.minW or h < self.minH or w > self.maxWFrac * frameW: return False
        return self.minAspect <= w / h <= self.maxAspect


class PlateDetector:
    def __init__(self, folder, engine="auto", core=1, conf=0.25, nms=0.45, gate=None, threads=4, fast=False):
        folder = Path(folder)
        info = modelInfo(folder)
        self.height, self.width = (info["size"], info["size"]) if isinstance(info["size"], int) else info["size"]
        self.sess, self.backend = openSession(folder, engine, core, threads)
        inp = self.sess.get_inputs()[0]
        self.inName, self.raw = inp.name, inp.type == "tensor(uint8)"
        self.conf, self.nms, self.gate, self.core, self.fast, self.planes = conf, nms, gate or GeometryGate(), core, fast, None
        outs = self.sess.run(None, {self.inName: np.zeros((1, 3, self.height, self.width), np.uint8 if self.raw else np.float32)})
        if not headsValid([np.asarray(o) for o in outs], self.height, self.width):
            raise RuntimeError(f"{folder}: beklenen 6 YOLOv8 baş tensörü yerine {[np.asarray(o).shape for o in outs]} geldi")
        self.label = f"{'C7x' + str(core) if self.backend == 'tidl' else 'CPU'} {self.width}x{self.height}"

    def blob(self, frame):
        padded, letter = letterbox(frame, self.height, self.width)
        planes = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))[None]
        return (planes if self.raw else planes.astype(np.float32) / 255.0), letter

    def decode(self, blob, letter, frameW, frameH):
        boxes = decodeHeads(self.sess.run(None, {self.inName: blob}), self.height, letter, frameW, frameH, self.conf, self.nms, self.fast)
        return [b for b in boxes if self.gate.ok(b, frameW)]

    def infer(self, frame):
        blob, letter = self.blob(frame)
        return self.decode(blob, letter, frame.shape[1], frame.shape[0])

    def inferPrescaled(self, rgb, frameW, frameH):
        ratio, nw, nh, padX, padY = letterGeometry(frameH, frameW, self.height, self.width)
        if self.raw and rgb.shape[:2] == (self.height, self.width) == (nh, nw):
            if self.planes is None: self.planes = np.empty((1, 3, self.height, self.width), np.uint8)
            cv2.split(rgb, [self.planes[0, 0], self.planes[0, 1], self.planes[0, 2]])
            return self.decode(self.planes, (ratio, padX, padY), frameW, frameH)
        if rgb.shape[:2] != (self.height, self.width):
            canvas = np.full((self.height, self.width, 3), 114, np.uint8)
            canvas[padY:padY + nh, padX:padX + nw] = rgb if rgb.shape[:2] == (nh, nw) else cv2.resize(rgb, (nw, nh))
            rgb = canvas
        planes = np.ascontiguousarray(rgb.transpose(2, 0, 1))[None]
        return self.decode(planes if self.raw else planes.astype(np.float32) / 255.0, (ratio, padX, padY), frameW, frameH)

    def close(self):
        self.sess = None
