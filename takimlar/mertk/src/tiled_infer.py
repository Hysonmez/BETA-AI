#!/usr/bin/env python3
"""
SigmaFOD-TileNPU — Cift C7x-MMA (2x2 TOPS) Paralel Dilimlemeli (SAHI-Edge) Cikarim Motoru.

TIDL Slice operatorunun batch=1 kisiti nedeniyle iki bagimsiz batch=1 InferenceSession
(core_number=1 ve core_number=2) acilir; 1080p/1200p goruntu %20 ortusmeli 2x2 (4 dilim)
olarak paralel islenir ve vektorize Cross-Tile IoS/IoU-NMS ile birlestirilir.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int


def generate_2x2_tiles(
    height: int, width: int, overlap: float = 0.20
) -> List[Tuple[int, int, int, int]]:
    """Goruntuyu %overlap ortusmeli 2x2 (4 adet) (x1, y1, x2, y2) dilime boler."""
    half_w = width / 2.0
    half_h = height / 2.0
    pad_w = int(round(half_w * overlap))
    pad_h = int(round(half_h * overlap))

    x_mid = width // 2
    y_mid = height // 2

    xs = [
        (0, min(width, x_mid + pad_w)),
        (max(0, x_mid - pad_w), width),
    ]
    ys = [
        (0, min(height, y_mid + pad_h)),
        (max(0, y_mid - pad_h), height),
    ]
    tiles = []
    for y1, y2 in ys:
        for x1, x2 in xs:
            tiles.append((x1, y1, x2, y2))
    return tiles


def letterbox_bgr(
    img_bgr: np.ndarray, input_size: int = 416, pad_val: int = 114
) -> Tuple[np.ndarray, float, int, int]:
    """YOLOX uyumlu oranti koruyan letterbox + NCHW float32 [1, 3, H, W] (RGB, 0..255)."""
    h, w = img_bgr.shape[:2]
    scale = min(input_size / float(h), input_size / float(w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_size, input_size, 3), pad_val, dtype=np.uint8)
    pad_x = (input_size - new_w) // 2
    pad_y = (input_size - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    # YOLOX-Lite (edgeai-yolox) varsayilan olarak RGB 0..255 float32 bekler
    rgb = canvas[:, :, ::-1].astype(np.float32)
    blob = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])
    return blob, scale, pad_x, pad_y


def decode_yolox_raw(
    raw: np.ndarray,
    input_size: int,
    conf_thresh: float,
    strides: Sequence[int] = (8, 16, 32),
) -> np.ndarray:
    """
    Ham YOLOX cikisini ([1, N, 5+C] veya [N, 5+C]) [M, 6] (x1, y1, x2, y2, score, cls) formatina cevirir.
    Eger cikis zaten TIDL/ONNX tarafindan cozulmus [N, 6] veya [1, N, 6] ise dogrudan filtreler.
    """
    arr = np.asarray(raw)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]

    # Zaten [N, 6] (x1, y1, x2, y2, score, cls) veya [N, 5] formatindaysa
    if arr.ndim == 2 and arr.shape[1] == 6:
        mask = arr[:, 4] >= conf_thresh
        return arr[mask].astype(np.float32)

    if arr.ndim != 2 or arr.shape[1] < 6:
        return np.zeros((0, 6), dtype=np.float32)

    # Standart YOLOX grid decode: [cx_off, cy_off, w_log, h_log, obj, cls0, cls1, ...]
    grids = []
    expanded_strides = []
    for s in strides:
        gh = input_size // s
        gw = input_size // s
        xv, yv = np.meshgrid(np.arange(gw, dtype=np.float32), np.arange(gh, dtype=np.float32))
        grid = np.stack((xv, yv), axis=2).reshape(-1, 2)
        grids.append(grid)
        expanded_strides.append(np.full((grid.shape[0], 1), float(s), dtype=np.float32))

    all_grids = np.concatenate(grids, axis=0)
    all_strides = np.concatenate(expanded_strides, axis=0)

    if arr.shape[0] != all_grids.shape[0]:
        # Kismi/zaten piksel koordinatli [cx, cy, w, h, obj, cls...] fallback
        obj = arr[:, 4:5]
        cls_probs = arr[:, 5:]
        scores_mat = obj * cls_probs
        cls_ids = np.argmax(scores_mat, axis=1)
        scores = scores_mat[np.arange(len(arr)), cls_ids]
        keep = scores >= conf_thresh
        if not np.any(keep):
            return np.zeros((0, 6), dtype=np.float32)
        cx, cy, bw, bh = arr[keep, 0], arr[keep, 1], arr[keep, 2], arr[keep, 3]
        x1 = cx - bw * 0.5
        y1 = cy - bh * 0.5
        x2 = cx + bw * 0.5
        y2 = cy + bh * 0.5
        return np.stack([x1, y1, x2, y2, scores[keep], cls_ids[keep].astype(np.float32)], axis=1)

    xy = (arr[:, :2] + all_grids) * all_strides
    wh = np.exp(np.clip(arr[:, 2:4], -10.0, 10.0)) * all_strides
    obj = arr[:, 4:5]
    cls_probs = arr[:, 5:]
    scores_mat = obj * cls_probs
    cls_ids = np.argmax(scores_mat, axis=1)
    scores = scores_mat[np.arange(len(arr)), cls_ids]

    keep = scores >= conf_thresh
    if not np.any(keep):
        return np.zeros((0, 6), dtype=np.float32)

    xy = xy[keep]
    wh = wh[keep]
    x1 = xy[:, 0] - wh[:, 0] * 0.5
    y1 = xy[:, 1] - wh[:, 1] * 0.5
    x2 = xy[:, 0] + wh[:, 0] * 0.5
    y2 = xy[:, 1] + wh[:, 1] * 0.5
    return np.stack([x1, y1, x2, y2, scores[keep], cls_ids[keep].astype(np.float32)], axis=1)


def cross_tile_ios_nms(
    boxes: np.ndarray,
    iou_thresh: float = 0.45,
    ios_thresh: float = 0.65,
) -> List[Detection]:
    """
    Vektorize Cross-Tile NMS: Dilim sinirlarinda bolunen kucuk FOD nesnelerinin
    cift kutu uretmesini engellemek icin hem IoU hem IoS (Intersection over Smaller) kullanir.
    boxes: [N, 6] -> (x1, y1, x2, y2, score, class_id)
    """
    if boxes.shape[0] == 0:
        return []

    results: List[Detection] = []
    unique_classes = np.unique(boxes[:, 5].astype(np.int32))
    for cls_id in unique_classes:
        cls_boxes = boxes[boxes[:, 5].astype(np.int32) == cls_id]
        order = np.argsort(-cls_boxes[:, 4])
        cls_boxes = cls_boxes[order]

        x1 = cls_boxes[:, 0]
        y1 = cls_boxes[:, 1]
        x2 = cls_boxes[:, 2]
        y2 = cls_boxes[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

        suppressed = np.zeros(len(cls_boxes), dtype=bool)
        for i in range(len(cls_boxes)):
            if suppressed[i]:
                continue
            results.append(
                Detection(
                    x1=float(x1[i]),
                    y1=float(y1[i]),
                    x2=float(x2[i]),
                    y2=float(y2[i]),
                    score=float(cls_boxes[i, 4]),
                    class_id=int(cls_id),
                )
            )
            if i + 1 >= len(cls_boxes):
                break
            xx1 = np.maximum(x1[i], x1[i + 1 :])
            yy1 = np.maximum(y1[i], y1[i + 1 :])
            xx2 = np.minimum(x2[i], x2[i + 1 :])
            yy2 = np.minimum(y2[i], y2[i + 1 :])

            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            union = areas[i] + areas[i + 1 :] - inter + 1e-6
            min_area = np.minimum(areas[i], areas[i + 1 :]) + 1e-6

            iou = inter / union
            ios = inter / min_area
            dup = (iou >= iou_thresh) | (ios >= ios_thresh)
            suppressed[i + 1 :] |= dup

    results.sort(key=lambda d: d.score, reverse=True)
    return results


class DualC7xTiledDetector:
    """
    T3 Gemstone O1 (TI AM67A) uzerinde iki bagimsiz batch=1 TIDL oturumu
    (core_number=1 ve core_number=2) ile paralel 2x2 SAHI-Edge tespit motoru.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        artifacts_dir: str | Path,
        input_size: int = 416,
        provider: str = "tidl",
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        ios_thresh: float = 0.65,
        overlap: float = 0.20,
        dual_core: bool = True,
        debug_level: int = 0,
    ) -> None:
        self.onnx_path = str(onnx_path)
        self.artifacts_dir = str(artifacts_dir)
        self.input_size = int(input_size)
        self.provider = provider.lower()
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.ios_thresh = float(ios_thresh)
        self.overlap = float(overlap)
        self.dual_core = bool(dual_core)
        self.debug_level = int(debug_level)

        self.sessions: List[ort.InferenceSession] = []
        self._init_sessions()
        self.input_name = self.sessions[0].get_inputs()[0].name
        self.output_names = [o.name for o in self.sessions[0].get_outputs()]
        self._pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=2) if len(self.sessions) > 1 else None
        )

    def _create_session(self, core_number: int) -> ort.InferenceSession:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1

        available = ort.get_available_providers()
        if self.provider == "tidl" and "TIDLExecutionProvider" in available:
            tidl_opts = {
                "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
                "artifacts_folder": self.artifacts_dir,
                "core_number": str(core_number),
                "debug_level": str(self.debug_level),
            }
            return ort.InferenceSession(
                self.onnx_path,
                sess_options=sess_opts,
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[tidl_opts, {}],
            )
        return ort.InferenceSession(
            self.onnx_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def _init_sessions(self) -> None:
        if self.provider == "tidl" and self.dual_core:
            self.sessions = [self._create_session(1), self._create_session(2)]
        else:
            self.sessions = [self._create_session(1)]

    def _infer_crop(
        self,
        session: ort.InferenceSession,
        crop_bgr: np.ndarray,
        offset_x: int,
        offset_y: int,
        full_w: int,
        full_h: int,
    ) -> np.ndarray:
        blob, scale, pad_x, pad_y = letterbox_bgr(crop_bgr, self.input_size)
        outputs = session.run(self.output_names, {self.input_name: blob})
        dets = decode_yolox_raw(outputs[0], self.input_size, self.conf_thresh)
        if dets.shape[0] == 0:
            return dets

        # Letterbox -> dilim koordinati -> tam kare koordinati
        dets[:, [0, 2]] = (dets[:, [0, 2]] - pad_x) / scale + offset_x
        dets[:, [1, 3]] = (dets[:, [1, 3]] - pad_y) / scale + offset_y
        dets[:, [0, 2]] = np.clip(dets[:, [0, 2]], 0.0, float(full_w))
        dets[:, [1, 3]] = np.clip(dets[:, [1, 3]], 0.0, float(full_h))
        return dets

    def detect_single_frame(self, img_bgr: np.ndarray) -> List[Detection]:
        """Kiyaslama (ablation) amacli tek-kare 416x416 cikarim."""
        h, w = img_bgr.shape[:2]
        dets = self._infer_crop(self.sessions[0], img_bgr, 0, 0, w, h)
        return cross_tile_ios_nms(dets, self.iou_thresh, self.ios_thresh)

    def detect_tiled(self, img_bgr: np.ndarray) -> List[Detection]:
        """2x2 %20 ortusmeli paralel Cift-C7x (core_number=1 & 2) cikarim."""
        h, w = img_bgr.shape[:2]
        # Kucuk karelerde (<=512px) gereksiz bolmeyi onle
        if max(h, w) <= self.input_size + 96:
            return self.detect_single_frame(img_bgr)

        tiles = generate_2x2_tiles(h, w, self.overlap)
        if self._pool is not None and len(self.sessions) == 2:
            # Core 1 -> Dilim 0 ve 2 | Core 2 -> Dilim 1 ve 3 (es zamanli)
            def run_pair(sess_idx: int, indices: Tuple[int, int]) -> List[np.ndarray]:
                out = []
                sess = self.sessions[sess_idx]
                for idx in indices:
                    x1, y1, x2, y2 = tiles[idx]
                    out.append(self._infer_crop(sess, img_bgr[y1:y2, x1:x2], x1, y1, w, h))
                return out

            fut1 = self._pool.submit(run_pair, 0, (0, 2))
            fut2 = self._pool.submit(run_pair, 1, (1, 3))
            all_parts = fut1.result() + fut2.result()
        else:
            all_parts = [
                self._infer_crop(self.sessions[0], img_bgr[y1:y2, x1:x2], x1, y1, w, h)
                for (x1, y1, x2, y2) in tiles
            ]

        non_empty = [p for p in all_parts if p.shape[0] > 0]
        if not non_empty:
            return []
        merged = np.concatenate(non_empty, axis=0)
        return cross_tile_ios_nms(merged, self.iou_thresh, self.ios_thresh)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
