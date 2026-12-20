"""Separate the camera deadline from slower ONNX inference on a single held frame."""
from dataclasses import dataclass
import json
from threading import Condition, Thread
from time import monotonic

import numpy as np

from youthx.inspection import Region, box_iou
from youthx.references import Defect, region_bounds

CLASSES = ("oil", "discoloration", "hole", "scratch")
NAMES = dict(zip(CLASSES, ("Yağ", "Renk lekesi", "Delik", "Kesik")))
NAMES["paint"] = "Boya"


def caption(hit):
    if hit.score is None:
        return hit.label
    return f"{NAMES[hit.kind]}  %{100*hit.score:.0f}"


def decode(output, size, roi, threshold=0.25):
    x, y, w, h = roi
    scale = size / max(w, h)
    dx, dy = (size-round(w*scale))//2, (size-round(h*scale))//2
    if output.ndim != 3 or output.shape[:2] != (1, 8) or not np.isfinite(output).all():
        raise ValueError("YOLO11s çıkışı geçersiz")
    pred = output[0].T
    # SIMD sigmoid can round a near-zero score just below zero.
    classes = pred[:,4:]
    if (classes < -1e-6).any() or (classes > 1.000001).any():
        raise ValueError(f"YOLO11s skor aralığı geçersiz: {classes.min()}..{classes.max()}")
    scores = np.clip(classes.max(axis=1),0,1)
    hits = []
    for i in np.argsort(-scores):
        if scores[i] < threshold:
            break
        cx, cy, bw, bh = map(float, pred[i, :4])
        kind = CLASSES[int(pred[i, 4:].argmax())]
        l, r = [x + min(w, max(0, round((v-dx)/scale))) for v in (cx-bw/2, cx+bw/2)]
        t, b = [y + min(h, max(0, round((v-dy)/scale))) for v in (cy-bh/2, cy+bh/2)]
        if l >= r or t >= b:
            continue
        if any(hit.kind == kind and box_iou(region_bounds(hit.region), (l,t,r,b)) > .7 for hit in hits):
            continue
        hits.append(Defect(Region(l,t,r,b,0),kind,matched=True,score=float(scores[i])))
        if len(hits) == 12:
            break
    return hits


class OnnxReview:
    def __init__(self, root, roi):
        from PIL import Image
        import onnxruntime as ort
        self.image = Image
        self.roi = roi
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        def load(path):
            return ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
        self.threshold = float(json.loads((root/"stop-v2/alarm.json").read_text())["threshold"])
        if not 0 < self.threshold < 1:
            raise ValueError("DINOv2 eşiği geçersiz")
        self.alarm = load(root/"stop-v2/alarm.onnx")
        self.detector = load(root/"detect-v2/best.onnx")

    def analyze(self, frame, progress):
        x,y,w,h = self.roi
        im = self.image.fromarray(frame.pixels[y:y+h,x:x+w])
        rgb = np.asarray(im.resize((392,392), self.image.Resampling.BICUBIC), np.float32)
        score = float(self.alarm.run(None, {"rgb":rgb.transpose(2,0,1)[None]})[0].item())
        if not 0 <= score <= 1:
            raise ValueError("DINOv2 çıkışı geçersiz")
        verdict = "kusur adayı" if score >= self.threshold else "kusur doğrulanmadı"
        detail = f"DINOv2  {verdict} ({score:.2f})"
        progress(detail + "  ·  YOLO11s inceliyor…")
        hits = detect(self.detector,im,self.roi)
        return detail + (f"  ·  YOLO11s  {len(hits)} kutu" if hits else "  ·  YOLO11s  kutu yok"), hits


def detect(detector, im, roi):
    from PIL import Image
    inp = detector.get_inputs()[0]
    size = inp.shape[-1]
    w,h = im.size
    scale = size / max(w, h)
    nw, nh = round(w*scale), round(h*scale)
    square = Image.new("RGB",(size,size),(114,114,114))
    square.paste(im.resize((nw,nh), Image.Resampling.BILINEAR), ((size-nw)//2,(size-nh)//2))
    tensor = np.asarray(square,np.float32).transpose(2,0,1)[None]/255
    return decode(detector.run(None,{inp.name:tensor})[0],size,roi)


class PreviewDetector:
    """Pull only a fresh frame when free. Never queue video or affect the interlock."""
    def __init__(self,path,station,closing):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.add_session_config_entry("session.intra_op.allow_spinning","0")
        self.model = ort.InferenceSession(str(path),options,providers=["CPUExecutionProvider"])
        self.station,self.closing = station,closing
        self.result = None

    def run(self):
        from PIL import Image
        x,y,w,h = self.station.roi
        last = None
        while not self.closing.wait(.025):
            state = self.station.snapshot()
            review = state["review"]
            frame = review.frame if review else state["live"]
            if not frame or frame is last or (review.done if review else not state["fresh"]):
                continue
            last = frame
            try:
                im = Image.fromarray(frame.pixels[y:y+h,x:x+w])
                hits = detect(self.model,im,self.station.roi)
                elapsed = monotonic()-frame.captured
                self.result = Result(frame,"",tuple(hits),True)
                if hits or frame.number % 10 == 0:
                    print(f"YOLO #{frame.number} {elapsed:.2f}s " +
                          (", ".join(map(caption,hits)) or "kutu yok"),flush=True)
            except Exception as exc:
                print(f"Önizleme hatası: {exc}",flush=True)
                self.result = Result(frame,"Model hatası",done=True)
                self.closing.wait(1)


@dataclass(frozen=True)
class Result:
    frame: object
    text: str
    hits: tuple = ()
    done: bool = False


class Reviewer:
    """Only the newest request can publish. Old results cannot re-arm or clear a stop."""
    def __init__(self, model):
        self.model = model
        self.cv = Condition()
        self.request = self.result = None
        self.closed = False
        self.thread = Thread(target=self._loop, name="YouthX-review", daemon=True)
        self.thread.start()

    def submit(self, frame):
        with self.cv:
            self.request = frame
            self.result = Result(frame,"DINOv2 ve YOLO11s incelemesi bekleniyor…")
            self.cv.notify()

    def clear(self):
        with self.cv:
            self.request = self.result = None

    def snapshot(self):
        with self.cv:
            return self.result

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify()
        self.thread.join()

    def _publish(self, frame, text, hits=(), done=False):
        with self.cv:
            if self.result is not None and self.result.frame is frame and not self.closed:
                self.result = Result(frame,text,tuple(hits),done)
                print(f"İnceleme #{frame.number} | {text}",flush=True)

    def _loop(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.closed or self.request is not None)
                if self.closed:
                    return
                frame, self.request = self.request, None
            start = monotonic()
            try:
                self._publish(frame,"DINOv2 inceliyor…")
                text, hits = self.model.analyze(frame, lambda msg: self._publish(frame,msg))
                self._publish(frame,f"{text}  ·  {monotonic()-start:.1f} s",hits,True)
            except Exception as exc:
                print(f"Model hatası: {exc}",flush=True)
                self._publish(frame,"İnceleme başarısız. Kareyi elle kontrol edin.",done=True)
