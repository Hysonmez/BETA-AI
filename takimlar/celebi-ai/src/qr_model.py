"""QR detection model shared by the live camera app (qr_cam.py) and the evaluation (degerlendir.py).

Model: YOLOX-tiny-lite (TI edgeai-mmdetection), 1 class "qr", input 1x3x416x416 BGR 0-255.
Decode and NMS are inside the model; on the board TIDL runs the whole graph on the C7x/MMA
(one subgraph, 269 of 269 nodes), outputs dets [1,N,5] (x1,y1,x2,y2,score in 416 input pixels)
and labels [1,N].
"""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

INPUT_SIZE = 416
PAD_VALUE = 114
MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


def letterbox(bgr, canvas=None, blob=None):
    """TI YOLOX preprocessing: keep aspect ratio, image top-left, 114 padding right/bottom.
    Returns (NCHW float32 tensor, scale).

    canvas (416x416x3 uint8) and blob (1x3x416x416 float32) are reused when given: the returned tensor
    is then blob itself and is overwritten by the next call. HWC uint8 -> NCHW float32 is done channel
    by channel into blob; the values are identical to cv2.dnn.blobFromImage, which is several ms slower
    on the A53."""
    h, w = bgr.shape[:2]
    r = min(INPUT_SIZE / w, INPUT_SIZE / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    if canvas is None:
        canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), PAD_VALUE, np.uint8)
    else:
        canvas[:] = PAD_VALUE
    if blob is None:
        blob = np.empty((1, 3, INPUT_SIZE, INPUT_SIZE), np.float32)
    canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    for c, plane in enumerate(cv2.split(canvas)):
        blob[0, c] = plane
    return blob, r


class Detector:
    """cpu=False: TIDLExecutionProvider with the compiled artifacts (needs root + /opt/t3-edgeai-env).
    cpu=True: the same ONNX on the A53 cores only (for the accelerator vs CPU comparison)."""

    def __init__(self, model=MODEL_DIR / "model.onnx", artifacts=MODEL_DIR / "artifacts", cpu=False):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if cpu:
            providers, opts = ["CPUExecutionProvider"], [{}]
        else:
            if "TIDLExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("TIDLExecutionProvider yok: root olarak ve /opt/t3-edgeai-env yuklu calistirin")
            providers, opts = ["TIDLExecutionProvider", "CPUExecutionProvider"], [{"artifacts_folder": str(artifacts)}, {}]
        self.sess = ort.InferenceSession(str(model), sess_options=so, providers=providers, provider_options=opts)
        self.inp = self.sess.get_inputs()[0].name
        self.canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), PAD_VALUE, np.uint8)
        self.blob = np.empty((1, 3, INPUT_SIZE, INPUT_SIZE), np.float32)

    def prepare(self, bgr):
        """letterbox() into this detector's own buffers; the tensor is valid until the next call."""
        return letterbox(bgr, self.canvas, self.blob)

    def infer(self, x):
        """Raw model call on a prepared tensor; returns dets [N,5] in 416-input pixels."""
        outs = [np.asarray(o) for o in self.sess.run(None, {self.inp: x})]
        # dets is the output whose last dim is 5 and that has >= 2 dims (labels is [1,N]; N may be 5)
        return next(o for o in outs if o.ndim >= 2 and o.shape[-1] == 5).reshape(-1, 5)

    def __call__(self, bgr, conf):
        """Boxes (int x1,y1,x2,y2 in image pixels) and scores >= conf."""
        h, w = bgr.shape[:2]
        x, r = self.prepare(bgr)
        dets = self.infer(x)
        return to_image_boxes(dets, r, w, h, conf)


def to_image_boxes(dets, r, w, h, conf):
    dets = dets[dets[:, 4] >= conf]
    boxes = dets[:, :4] / r
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
    return boxes.astype(int), dets[:, 4]


# ---------- QR decoding (zbar) ----------
CROP_MARGIN = 0.15          # the box can cut the corners of a tilted code
MIN_DECODE_SIDE = 240       # small crops are upscaled before decoding

try:
    from pyzbar import pyzbar   # apt: python3-pyzbar libzbar0
except ImportError:
    pyzbar = None


def crop_for_decode(bgr, box):
    """Box + margin, gray, small crops upscaled. Returns a new array (safe to use in another thread)."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = int((x2 - x1) * CROP_MARGIN), int((y2 - y1) * CROP_MARGIN)
    crop = bgr[max(0, y1 - my):min(h, y2 + my), max(0, x1 - mx):min(w, x2 + mx)]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    side = min(gray.shape)
    if side < MIN_DECODE_SIDE:
        f = MIN_DECODE_SIDE / max(side, 1)
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    return gray


def decode(gray):
    """QR text with zbar, "" if unreadable or zbar is missing. OpenCV's QRCodeDetector is not used:
    the board's OpenCV 4.5.4 (Ubuntu build) has no QUIRC, so it localizes but never decodes."""
    if gray is None or pyzbar is None:
        return ""
    res = pyzbar.decode(gray, symbols=[pyzbar.ZBarSymbol.QRCODE])
    return res[0].data.decode("utf-8", "replace") if res else ""
