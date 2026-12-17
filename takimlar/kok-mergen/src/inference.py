#!/usr/bin/env python3
"""DecoyGuard-Edge ONNXRuntime Çıkarım Motoru (TIDLExecutionProvider -> CPU Fallback).

T3 Gemstone O1 (TI AM67A SoC) üzerinde TIDLExecutionProvider ile donanım hızlandırmalı
çıkarım yapar; TIDL derleme dosyaları veya sağlayıcısı yoksa otomatik olarak
CPUExecutionProvider yedeğine düşer.

Bileşenler:
  - DecoyClassifierORT : 2. Aşama MobileNetV3-Small (224x224, %30 context padding)
  - YoloDetectorORT    : 1. Aşama YOLOv8-Nano ONNX (opsiyonel; saf NumPy+OpenCV NMS)
  - DecoyGuardPipeline : 1. Aşama + 2. Aşama + 3. Aşama (ParallaxChecker) orkestrasyonu
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from parallax_check import ParallaxChecker, ParallaxResult

DEFAULT_CLASSES = ("real_sam", "decoy_sam", "real_jet", "decoy_jet")
DECOY_CLASSES = {"decoy_sam", "decoy_jet"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class ClassificationOutput:
    class_id: int
    class_name: str
    confidence: float
    is_decoy: bool
    decision: str  # "REAL - ENGAGE" | "DECOY - DO NOT ENGAGE"
    probs: list[float]
    latency_ms: float


@dataclass
class DetectionOutput:
    bbox_xyxy: tuple[float, float, float, float]
    det_conf: float
    det_class_id: int
    classification: ClassificationOutput
    parallax: ParallaxResult | None = None


def create_ort_session(
    onnx_path: Path,
    artifacts_dir: Path | None = None,
    prefer_tidl: bool = True,
) -> tuple[ort.InferenceSession, str]:
    """TIDLExecutionProvider öncelikli, CPUExecutionProvider yedekli oturum oluşturur."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model dosyası bulunamadı: {onnx_path}")

    available = ort.get_available_providers()
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if prefer_tidl and "TIDLExecutionProvider" in available:
        art_path = artifacts_dir or (onnx_path.parent / f"{onnx_path.stem}_tidl_artifacts")
        if art_path.is_dir():
            tidl_opts: dict[str, Any] = {
                "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
                "artifacts_folder": str(art_path),
                "platform": os.environ.get("SOC", "AM67A"),
                "debug_level": 0,
            }
            try:
                session = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=sess_opts,
                    providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                    provider_options=[tidl_opts, {}],
                )
                active = session.get_providers()[0]
                return session, active
            except Exception as exc:
                print(f"[UYARI] TIDLExecutionProvider başlatılamadı, CPU'ya düşülüyor: {exc}")

    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    return session, "CPUExecutionProvider"


def crop_context_224(
    image_bgr: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float] | None = None,
    pad_ratio: float = 0.30,
    img_size: int = 224,
) -> np.ndarray:
    """Hedef kutusuna %30 çevre payı ekleyip 224x224 boyutuna kırpar."""
    h, w = image_bgr.shape[:2]
    if bbox_xyxy is not None:
        x1, y1, x2, y2 = bbox_xyxy
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        cx1 = int(max(0, np.floor(x1 - bw * pad_ratio)))
        cy1 = int(max(0, np.floor(y1 - bh * pad_ratio)))
        cx2 = int(min(w, np.ceil(x2 + bw * pad_ratio)))
        cy2 = int(min(h, np.ceil(y2 + bh * pad_ratio)))
        crop = image_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            crop = image_bgr
    else:
        crop = image_bgr
    return cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_AREA)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


class DecoyClassifierORT:
    """2. Aşama: MobileNetV3-Small ONNX Sınıflandırıcı."""

    def __init__(
        self,
        onnx_path: Path,
        artifacts_dir: Path | None = None,
        prefer_tidl: bool = True,
        pad_ratio: float = 0.30,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.pad_ratio = pad_ratio
        self.session, self.active_provider = create_ort_session(
            self.onnx_path, artifacts_dir=artifacts_dir, prefer_tidl=prefer_tidl
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.img_size = 224
        self.classes = list(DEFAULT_CLASSES)

        meta_path = self.onnx_path.parent / "classes.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "classes" in meta:
                self.classes = list(meta["classes"])
            if "img_size" in meta:
                self.img_size = int(meta["img_size"])

    def preprocess(
        self,
        image_bgr: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float] | None = None,
    ) -> np.ndarray:
        crop = crop_context_224(image_bgr, bbox_xyxy=bbox_xyxy, pad_ratio=self.pad_ratio, img_size=self.img_size)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        chw = np.transpose(norm, (2, 0, 1))
        return np.expand_dims(chw, axis=0).astype(np.float32)

    def predict(
        self,
        image_bgr: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float] | None = None,
    ) -> ClassificationOutput:
        t0 = time.perf_counter()
        tensor = self.preprocess(image_bgr, bbox_xyxy=bbox_xyxy)
        logits = self.session.run([self.output_name], {self.input_name: tensor})[0][0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        probs = softmax(logits.astype(np.float32))
        cls_id = int(np.argmax(probs))
        cls_name = self.classes[cls_id]
        conf = float(probs[cls_id])
        is_decoy = cls_name in DECOY_CLASSES
        decision = "DECOY - DO NOT ENGAGE" if is_decoy else "REAL - ENGAGE"

        return ClassificationOutput(
            class_id=cls_id,
            class_name=cls_name,
            confidence=conf,
            is_decoy=is_decoy,
            decision=decision,
            probs=[float(p) for p in probs],
            latency_ms=latency_ms,
        )


class YoloDetectorORT:
    """1. Aşama: YOLOv8-Nano ONNX Dedektör (torch/ultralytics bağımsız)."""

    def __init__(
        self,
        onnx_path: Path,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        target_class_ids: set[int] | None = None,
        artifacts_dir: Path | None = None,
        prefer_tidl: bool = True,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.target_class_ids = target_class_ids
        self.session, self.active_provider = create_ort_session(
            self.onnx_path, artifacts_dir=artifacts_dir, prefer_tidl=prefer_tidl
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.output_name = self.session.get_outputs()[0].name
        self.img_size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640

    def _letterbox(self, img: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
        h, w = img.shape[:2]
        scale = min(self.img_size / h, self.img_size / w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_w = (self.img_size - nw) // 2
        pad_h = (self.img_size - nh) // 2
        canvas = np.full((self.img_size, self.img_size, 3), 114, dtype=np.uint8)
        canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
        return canvas, scale, (pad_w, pad_h)

    def detect(self, image_bgr: np.ndarray) -> tuple[list[tuple[tuple[float, float, float, float], float, int]], float]:
        t0 = time.perf_counter()
        orig_h, orig_w = image_bgr.shape[:2]
        canvas, scale, (pad_w, pad_h) = self._letterbox(image_bgr)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.expand_dims(np.transpose(rgb, (2, 0, 1)), axis=0)

        raw = self.session.run([self.output_name], {self.input_name: blob})[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # YOLOv8 çıkışı: (1, 4 + num_classes, num_anchors) -> (num_anchors, 4 + num_classes)
        preds = raw[0]
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confs = class_scores[np.arange(len(class_ids)), class_ids]

        mask = confs >= self.conf_threshold
        if self.target_class_ids is not None:
            mask &= np.isin(class_ids, list(self.target_class_ids))

        boxes_xywh = boxes_xywh[mask]
        confs = confs[mask]
        class_ids = class_ids[mask]

        if len(boxes_xywh) == 0:
            return [], latency_ms

        # xywh (center) -> xywh (top-left) for cv2.dnn.NMSBoxes
        x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0 - pad_w) / scale
        y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0 - pad_h) / scale
        bw = boxes_xywh[:, 2] / scale
        bh = boxes_xywh[:, 3] / scale

        nms_boxes = [[float(a), float(b), float(c), float(d)] for a, b, c, d in zip(x1, y1, bw, bh)]
        indices = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), self.conf_threshold, self.iou_threshold)

        results: list[tuple[tuple[float, float, float, float], float, int]] = []
        if len(indices) > 0:
            for idx in np.array(indices).ravel():
                bx1 = float(np.clip(x1[idx], 0, orig_w - 1))
                by1 = float(np.clip(y1[idx], 0, orig_h - 1))
                bx2 = float(np.clip(x1[idx] + bw[idx], bx1 + 1, orig_w))
                by2 = float(np.clip(y1[idx] + bh[idx], by1 + 1, orig_h))
                results.append(((bx1, by1, bx2, by2), float(confs[idx]), int(class_ids[idx])))
        return results, latency_ms


class DecoyGuardPipeline:
    """3 Katmanlı DecoyGuard-Edge Çıkarım Hattı (Zamansal EMA Yumuşatmalı)."""

    def __init__(
        self,
        classifier_onnx: Path,
        detector_onnx: Path | None = None,
        use_parallax: bool = True,
        prefer_tidl: bool = True,
        det_conf: float = 0.25,
        ema_alpha: float = 0.22,
        min_display_conf: float = 0.60,
    ) -> None:
        self.classifier = DecoyClassifierORT(classifier_onnx, prefer_tidl=prefer_tidl)
        self.detector: YoloDetectorORT | None = None
        if detector_onnx is not None and Path(detector_onnx).is_file():
            self.detector = YoloDetectorORT(
                Path(detector_onnx),
                conf_threshold=det_conf,
                prefer_tidl=prefer_tidl,
            )
        self.parallax_checker = ParallaxChecker() if use_parallax else None
        self.ema_alpha = ema_alpha
        self.min_display_conf = min_display_conf
        self._prev_frame: np.ndarray | None = None
        self._ema_probs: np.ndarray | None = None

    @property
    def active_provider(self) -> str:
        return self.classifier.active_provider

    def reset_temporal(self) -> None:
        self._prev_frame = None
        self._ema_probs = None

    def _apply_temporal_smoothing(self, cls_out: ClassificationOutput) -> ClassificationOutput:
        """Canlı kamera/video akışında titremeyi (flicker) önlemek için EMA olasılık yumuşatması."""
        probs = np.array(cls_out.probs, dtype=np.float32)
        if self._ema_probs is None:
            self._ema_probs = probs
        else:
            self._ema_probs = (1.0 - self.ema_alpha) * self._ema_probs + self.ema_alpha * probs

        cls_id = int(np.argmax(self._ema_probs))
        cls_name = self.classifier.classes[cls_id]
        conf = float(self._ema_probs[cls_id])

        if conf < self.min_display_conf:
            return ClassificationOutput(
                class_id=cls_id,
                class_name=cls_name,
                confidence=conf,
                is_decoy=False,
                decision="SCANNING - LOW CONF",
                probs=[float(p) for p in self._ema_probs],
                latency_ms=cls_out.latency_ms,
            )

        is_decoy = cls_name in DECOY_CLASSES
        decision = "DECOY - DO NOT ENGAGE" if is_decoy else "REAL - ENGAGE"
        return ClassificationOutput(
            class_id=cls_id,
            class_name=cls_name,
            confidence=conf,
            is_decoy=is_decoy,
            decision=decision,
            probs=[float(p) for p in self._ema_probs],
            latency_ms=cls_out.latency_ms,
        )

    def process_frame(self, frame_bgr: np.ndarray) -> tuple[list[DetectionOutput], float]:
        """Tek kare üzerinde 1. Aşama (varsa) + 2. Aşama + EMA + 3. Aşama (paralaks) çalıştırır."""
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]

        if self.detector is not None:
            raw_dets, _ = self.detector.detect(frame_bgr)
        else:
            raw_dets = []

        # Dedektör yoksa veya kutu bulamadıysa tam kareyi (merkez odak) değerlendir
        if not raw_dets:
            margin_x, margin_y = w * 0.10, h * 0.10
            raw_dets = [((margin_x, margin_y, w - margin_x, h - margin_y), 1.0, -1)]

        outputs: list[DetectionOutput] = []
        for bbox, det_conf, det_cls in raw_dets:
            cls_out = self.classifier.predict(frame_bgr, bbox_xyxy=bbox)
            if len(raw_dets) == 1:
                cls_out = self._apply_temporal_smoothing(cls_out)

            parallax_res: ParallaxResult | None = None
            if self.parallax_checker is not None and self._prev_frame is not None:
                parallax_res = self.parallax_checker.check(self._prev_frame, frame_bgr, bbox)
                # Gölgesiz havada 2B boyama şüphesi + düşük güvenli real_jet durumunda maket uyarısı yükselt
                if (
                    parallax_res.flag == "2D_FLAT_DECOY_SUSPECT"
                    and cls_out.class_name == "real_jet"
                    and cls_out.confidence < 0.75
                ):
                    cls_out = ClassificationOutput(
                        class_id=self.classifier.classes.index("decoy_jet"),
                        class_name="decoy_jet",
                        confidence=cls_out.confidence,
                        is_decoy=True,
                        decision="DECOY - DO NOT ENGAGE",
                        probs=cls_out.probs,
                        latency_ms=cls_out.latency_ms,
                    )

            outputs.append(
                DetectionOutput(
                    bbox_xyxy=bbox,
                    det_conf=det_conf,
                    det_class_id=det_cls,
                    classification=cls_out,
                    parallax=parallax_res,
                )
            )

        self._prev_frame = frame_bgr.copy()
        total_ms = (time.perf_counter() - t0) * 1000.0
        return outputs, total_ms
