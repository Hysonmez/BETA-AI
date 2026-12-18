"""ONNX Runtime detector for YOLOv8-style models, no torch required.

The board ships onnxruntime, not PyTorch, so inference, decoding and NMS live
here in numpy. The exported graph is assumed to have no embedded NMS
(nms=False at export), producing a tensor shaped (1, 4 + n_classes, n_anchors)
with boxes in letterbox coordinates as cx, cy, w, h.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PAD_VALUE = 114


@dataclass(frozen=True)
class Detection:
    cls_id: int
    score: float
    box: np.ndarray  # x1, y1, x2, y2 in original image pixels

    @property
    def height(self) -> float:
        return float(self.box[3] - self.box[1])

    @property
    def width(self) -> float:
        return float(self.box[2] - self.box[0])

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Point where the object meets the floor -- used for zone testing."""
        return float((self.box[0] + self.box[2]) / 2.0), float(self.box[3])


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize preserving aspect ratio and pad to a square."""
    h, w = image.shape[:2]
    ratio = min(size / w, size / h)
    new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = size - new_w, size - new_h
    left, top = pad_w // 2, pad_h // 2
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas, ratio, (left, top)


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = np.array([box_iou(boxes[i], boxes[j]) for j in rest])
        order = rest[ious <= iou_threshold]
    return keep


def decode_predictions(
    output: np.ndarray,
    n_classes: int,
    ratio: float,
    pad: tuple[float, float],
    orig_shape: tuple[int, int],
    conf: float,
    iou: float,
) -> list[Detection]:
    """Turn a raw YOLO tensor into detections in original image coordinates."""
    pred = np.asarray(output, dtype=np.float32)
    if pred.ndim == 3:
        pred = pred[0]
    if pred.ndim != 2:
        raise ValueError(f"unexpected output shape {pred.shape}")

    # Ultralytics exports as (4 + nc, anchors) -- channels first. Some exports are
    # already (anchors, 4 + nc). Decide from the column counts, not from which
    # dimension is smaller: with a handful of anchors that test is wrong.
    expected = (n_classes + 4, n_classes + 5)
    if pred.shape[0] in expected:
        pred = pred.T
    elif pred.shape[1] not in expected:
        raise ValueError(
            f"output shape {pred.shape} matches neither 4+{n_classes} nor 5+{n_classes}; "
            "is model.path the right model for class_names?"
        )

    n_cols = pred.shape[1]
    if n_cols == n_classes + 5:
        # yolov5-style: cx, cy, w, h, obj, cls...
        boxes_raw = pred[:, :4]
        scores_all = pred[:, 4:5] * pred[:, 5:]
    else:
        # yolov8-style: cx, cy, w, h, cls...
        boxes_raw = pred[:, :4]
        scores_all = pred[:, 4:]

    cls_ids = scores_all.argmax(axis=1)
    confidences = scores_all[np.arange(len(cls_ids)), cls_ids]
    mask = confidences >= conf
    if not mask.any():
        return []

    boxes_raw = boxes_raw[mask]
    confidences = confidences[mask]
    cls_ids = cls_ids[mask]

    # cx, cy, w, h (letterbox space) -> x1, y1, x2, y2 (original image space)
    cx, cy, w, h = boxes_raw.T
    pad_x, pad_y = pad
    orig_h, orig_w = orig_shape
    x1 = (cx - w / 2 - pad_x) / ratio
    y1 = (cy - h / 2 - pad_y) / ratio
    x2 = (cx + w / 2 - pad_x) / ratio
    y2 = (cy + h / 2 - pad_y) / ratio
    boxes = np.clip(np.stack([x1, y1, x2, y2], axis=1), 0, [orig_w, orig_h, orig_w, orig_h])

    detections: list[Detection] = []
    for cls in np.unique(cls_ids):
        sel = cls_ids == cls
        idx = np.flatnonzero(sel)
        for kept in nms(boxes[sel], confidences[sel], iou):
            i = int(idx[kept])
            detections.append(Detection(int(cls_ids[i]), float(confidences[i]), boxes[i]))
    detections.sort(key=lambda d: d.score, reverse=True)
    return detections


class OnnxDetector:
    def __init__(
        self,
        model_path: str | Path,
        class_names: tuple[str, ...],
        imgsz: int = 640,
        conf: float = 0.35,
        iou: float = 0.45,
        providers: tuple[str, ...] = ("CPUExecutionProvider",),
        postproc: str | Path | None = None,
        artifacts: str | Path | None = None,
        debug_level: int = 0,
    ) -> None:
        import onnxruntime as ort

        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"model not found: {model_path}")

        available = ort.get_available_providers()
        self.postproc_session = None

        if postproc is not None:
            if artifacts is None:
                raise ValueError("TIDL model requires a tidl artifacts folder")
            artifacts = Path(artifacts)
            if not artifacts.is_dir():
                raise FileNotFoundError(f"artifacts folder not found: {artifacts}")
            if "TIDLExecutionProvider" not in available:
                raise RuntimeError(
                    "TIDLExecutionProvider is not available in this onnxruntime build"
                )
            postproc = Path(postproc)
            if not postproc.is_file():
                raise FileNotFoundError(f"postproc model not found: {postproc}")
            options = {"artifacts_folder": str(artifacts), "debug_level": int(debug_level)}
            self.session = ort.InferenceSession(
                str(model_path),
                providers=["TIDLExecutionProvider"],
                provider_options=[options],
            )
            self.postproc_session = ort.InferenceSession(
                str(postproc), providers=["CPUExecutionProvider"]
            )
            self.providers = ("TIDLExecutionProvider",)
            self.output_name = self.postproc_session.get_outputs()[0].name
        else:
            providers = tuple(p for p in providers if p in available) or ("CPUExecutionProvider",)
            self.session = ort.InferenceSession(str(model_path), providers=list(providers))
            self.output_name = self.session.get_outputs()[0].name
            self.providers = providers

        self.input_name = self.session.get_inputs()[0].name
        self.class_names = class_names
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou

    def _run(self, blob: np.ndarray) -> np.ndarray:
        if self.postproc_session is None:
            return self.session.run([self.output_name], {self.input_name: blob})[0]
        raw = self.session.run(None, {self.input_name: blob})
        by_name = {o.name: r for o, r in zip(self.session.get_outputs(), raw)}
        feed = {i.name: by_name[i.name] for i in self.postproc_session.get_inputs()}
        return self.postproc_session.run(None, feed)[0]

    def detect(self, image: np.ndarray) -> list[Detection]:
        lb, ratio, pad = letterbox(image, self.imgsz)
        blob = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])
        output = self._run(blob)
        return decode_predictions(
            output,
            n_classes=len(self.class_names),
            ratio=ratio,
            pad=pad,
            orig_shape=image.shape[:2],
            conf=self.conf,
            iou=self.iou,
        )
