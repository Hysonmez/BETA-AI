"""T3 Gemstone O1 (AM67A / TIDL NPU) için tam MediaPipe-uyumlu El Hattı.

MediaPipe Hands'in iki aşamalı mimarisini (`palm_detection_lite` + `hand_landmark_lite`)
doğrudan `onnxruntime` (TIDL NPU veya CPU) ya da `tflite_runtime` üzerinde koşturur:
1. Yalnızca takipte < 2 el varken `palm_detection_lite` (192x192, 2016 SSD çapa) çalışır.
2. Tespit edilen avuç içlerinden (bilek -> orta parmak kökü açısı, `scale=2.6`, `shift_y=-0.5`)
   hizalanmış döndürülmüş ROI üretilir.
3. `hand_landmark_lite` (224x224) her ROI'den 21 el eklemi, varlık ve el-yönü (handedness)
   çıkarır; sonraki karelerde 21 eklemden öz-takip (self-tracking) ile palm dedektörü atlanır.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tid_v2.core.backends import _canonicalize_mp_handedness
from tid_v2.core.schema import NUM_HAND_LANDMARKS, HandCandidate
from tid_v2.o1_deploy.o1_npu_backend import (
    RotatedHandROI,
    _basis_from_up_vec,
    _HandLandmarkRunner,
    compute_tracked_hand_roi,
    preprocess_rotated_hand_crop,
)

PALM_INPUT_SIZE: int = 192
HAND_INPUT_SIZE: int = 224


def generate_palm_anchors_192() -> np.ndarray:
    """MediaPipe palm_detection_lite (192x192) için 2016 SSD çapa merkezini [0, 1] üretir.

    Katman 1: stride=8  -> 24x24 x 2 = 1152 çapa
    Katman 2: stride=16 -> 12x12 x 6 =  864 çapa
    Toplam: 2016 çapa.
    """
    anchors: list[tuple[float, float]] = []
    for stride, num_per_cell in ((8, 2), (16, 6)):
        grid = PALM_INPUT_SIZE // stride
        for y in range(grid):
            cy = (y + 0.5) / float(grid)
            for x in range(grid):
                cx = (x + 0.5) / float(grid)
                for _ in range(num_per_cell):
                    anchors.append((cx, cy))
    return np.asarray(anchors, dtype=np.float32)


_PALM_ANCHORS_192: np.ndarray = generate_palm_anchors_192()


def preprocess_palm_letterbox(
    bgr_frame: np.ndarray,
    input_size: int = PALM_INPUT_SIZE,
    layout: str = "NCHW",
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Kareyi en-boy oranını koruyarak ortalanmış 192x192 RGB [0, 1] tensöre çevirir.

    Returns:
        (tensor, (pad_x_norm, pad_y_norm, scale_x, scale_y))
        Burada normalize 192x192 koordinatı (ux, uy) -> tam kare normalize (fx, fy):
            fx = (ux - pad_x_norm) / scale_x
            fy = (uy - pad_y_norm) / scale_y
    """
    h, w = bgr_frame.shape[:2]
    scale = min(float(input_size) / float(w), float(input_size) / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(bgr_frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

    pad_x = (input_size - nw) // 2
    pad_y = (input_size - nh) // 2
    canvas = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / np.float32(255.0)
    if layout.upper() == "NCHW":
        tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
    else:
        tensor = rgb[np.newaxis, ...]

    inv_in = 1.0 / float(input_size)
    meta = (
        float(pad_x) * inv_in,
        float(pad_y) * inv_in,
        float(nw) * inv_in,
        float(nh) * inv_in,
    )
    return np.ascontiguousarray(tensor, dtype=np.float32), meta


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _iou_xyxy(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(0.0, float((box[2] - box[0]) * (box[3] - box[1])))
    area_b = np.maximum(0.0, (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1]))
    return inter / np.maximum(area_a + area_b - inter, 1e-6)


def decode_palm_detections(
    outputs: list[np.ndarray],
    letterbox_meta: tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
    score_thresh: float = 0.50,
    iou_thresh: float = 0.30,
    max_hands: int = 2,
    input_size: int = PALM_INPUT_SIZE,
) -> list[RotatedHandROI]:
    """`palm_detection_lite` çıktılarını NMS + hizalı `RotatedHandROI` listesine çevirir."""
    regressors: np.ndarray | None = None
    scores_raw: np.ndarray | None = None
    for arr in outputs:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 3 and a.shape[1] == len(_PALM_ANCHORS_192):
            if a.shape[2] == 18:
                regressors = a[0]
            elif a.shape[2] == 1:
                scores_raw = a[0, :, 0]
        elif a.size == len(_PALM_ANCHORS_192) * 18:
            regressors = a.reshape(len(_PALM_ANCHORS_192), 18)
        elif a.size == len(_PALM_ANCHORS_192):
            scores_raw = a.reshape(len(_PALM_ANCHORS_192))

    if regressors is None or scores_raw is None:
        return []

    scores = _sigmoid(scores_raw)
    keep_idx = np.flatnonzero(scores >= float(score_thresh))
    if len(keep_idx) == 0:
        return []

    inv_in = 1.0 / float(input_size)
    pad_x_n, pad_y_n, scale_x_n, scale_y_n = letterbox_meta
    inv_sx = 1.0 / max(scale_x_n, 1e-6)
    inv_sy = 1.0 / max(scale_y_n, 1e-6)
    fw = float(frame_w)
    fh = float(frame_h)

    regs = regressors[keep_idx]
    anc = _PALM_ANCHORS_192[keep_idx]
    sc = scores[keep_idx]

    cx_n = anc[:, 0] + regs[:, 0] * inv_in
    cy_n = anc[:, 1] + regs[:, 1] * inv_in
    w_n = regs[:, 2] * inv_in
    h_n = regs[:, 3] * inv_in

    valid_mask = (
        np.isfinite(cx_n)
        & np.isfinite(cy_n)
        & np.isfinite(w_n)
        & np.isfinite(h_n)
        & (w_n > 1e-3)
        & (h_n > 1e-3)
        & (w_n < 3.0)
        & (h_n < 3.0)
        & (np.abs(cx_n) < 2.5)
        & (np.abs(cy_n) < 2.5)
    )
    if not np.any(valid_mask):
        return []
    regs = regs[valid_mask]
    anc = anc[valid_mask]
    sc = sc[valid_mask]
    cx_n = cx_n[valid_mask]
    cy_n = cy_n[valid_mask]
    w_n = w_n[valid_mask]
    h_n = h_n[valid_mask]

    # Tam kare piksel koordinatlarına geri dönüştür
    cx_px = (cx_n - pad_x_n) * inv_sx * fw
    cy_px = (cy_n - pad_y_n) * inv_sy * fh
    w_px = np.abs(w_n) * inv_sx * fw
    h_px = np.abs(h_n) * inv_sy * fh

    boxes = np.stack(
        [cx_px - 0.5 * w_px, cy_px - 0.5 * h_px, cx_px + 0.5 * w_px, cy_px + 0.5 * h_px],
        axis=1,
    )

    # Kilit noktalar: kp0 = bilek (regs[:, 4:6]), kp2 = orta parmak kökü (regs[:, 8:10])
    kp0_x = (anc[:, 0] + regs[:, 4] * inv_in - pad_x_n) * inv_sx * fw
    kp0_y = (anc[:, 1] + regs[:, 5] * inv_in - pad_y_n) * inv_sy * fh
    kp2_x = (anc[:, 0] + regs[:, 8] * inv_in - pad_x_n) * inv_sx * fw
    kp2_y = (anc[:, 1] + regs[:, 9] * inv_in - pad_y_n) * inv_sy * fh

    # Ağırlıklı NMS (MediaPipe tarzı yakın kutuları harmanlayarak kararlılık artırır)
    order = np.argsort(sc)[::-1]
    rois: list[RotatedHandROI] = []
    remaining = order.copy()

    while len(remaining) > 0 and len(rois) < max_hands:
        best_i = int(remaining[0])
        if len(remaining) == 1:
            cluster = remaining
            remaining = np.empty(0, dtype=np.int64)
        else:
            ious = _iou_xyxy(boxes[best_i], boxes[remaining])
            overlap_mask = ious >= float(iou_thresh)
            overlap_mask[0] = True  # Sıfır alanlı/NaN kutularda sonsuz döngüyü önle
            cluster = remaining[overlap_mask]
            remaining = remaining[~overlap_mask]

        weights = sc[cluster]
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-6:
            continue

        m_cx = float(np.sum(cx_px[cluster] * weights) / w_sum)
        m_cy = float(np.sum(cy_px[cluster] * weights) / w_sum)
        m_w = float(np.sum(w_px[cluster] * weights) / w_sum)
        m_h = float(np.sum(h_px[cluster] * weights) / w_sum)
        m_k0x = float(np.sum(kp0_x[cluster] * weights) / w_sum)
        m_k0y = float(np.sum(kp0_y[cluster] * weights) / w_sum)
        m_k2x = float(np.sum(kp2_x[cluster] * weights) / w_sum)
        m_k2y = float(np.sum(kp2_y[cluster] * weights) / w_sum)

        ex_x, ex_y, ey_x, ey_y = _basis_from_up_vec(m_k2x - m_k0x, m_k2y - m_k0y)
        box_size = max(m_w, m_h, 24.0)
        # MediaPipe palm -> hand ROI dönüşümü: shift_y = -0.5 * box_size (parmaklara doğru), scale = 2.6
        shift = -0.5 * box_size
        roi_cx = m_cx + shift * ey_x
        roi_cy = m_cy + shift * ey_y
        roi_side = float(np.clip(2.6 * box_size, 96.0, 420.0))

        rois.append(
            RotatedHandROI(
                cx=roi_cx,
                cy=roi_cy,
                side=roi_side,
                ex_x=ex_x,
                ex_y=ex_y,
                ey_x=ey_x,
                ey_y=ey_y,
            )
        )

    return rois


def parse_npu_hand_outputs(
    outputs: list[np.ndarray],
    roi: RotatedHandROI,
    frame_w: int,
    frame_h: int,
    presence_thresh: float = 0.45,
    input_size: int = HAND_INPUT_SIZE,
) -> HandCandidate | None:
    """`hand_landmark_lite` çıktılarını 21 eklem + kanonik handedness ile HandCandidate'a çevirir."""
    if not outputs:
        return None

    screen_arr: np.ndarray | None = None
    fallback_63: np.ndarray | None = None
    scalar_vals: list[float] = []

    for arr in outputs:
        a = np.asarray(arr, dtype=np.float32)
        if a.size == NUM_HAND_LANDMARKS * 3:
            if fallback_63 is None:
                fallback_63 = a.reshape(NUM_HAND_LANDMARKS, 3)
            if screen_arr is None and float(np.max(np.abs(a))) > 2.0:
                screen_arr = a.reshape(NUM_HAND_LANDMARKS, 3)
        elif a.size == 1:
            scalar_vals.append(float(np.squeeze(a)))

    if screen_arr is None:
        screen_arr = fallback_63
    if screen_arr is None:
        return None

    presence = scalar_vals[0] if len(scalar_vals) >= 1 else 1.0
    if presence < 0.0 or presence > 1.0:
        presence = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, presence))))
    if presence < presence_thresh:
        return None

    hint: str | None = None
    h_score = 0.0
    if len(scalar_vals) >= 2:
        h_raw = scalar_vals[1]
        if h_raw < 0.0 or h_raw > 1.0:
            h_raw = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, h_raw))))
        # MediaPipe hand_landmark_lite Identity_2: >= 0.5 -> selfie Right, < 0.5 -> selfie Left
        selfie_label = "Right" if h_raw >= 0.5 else "Left"
        hint = _canonicalize_mp_handedness(selfie_label, input_is_mirrored=False)
        h_score = float(h_raw if h_raw >= 0.5 else (1.0 - h_raw))

    half = 0.5 * float(input_size)
    inv_s = float(roi.side) / float(input_size)
    fw = max(1.0, float(frame_w))
    fh = max(1.0, float(frame_h))

    xyc = np.zeros((NUM_HAND_LANDMARKS, 3), dtype=np.float32)
    for i in range(NUM_HAND_LANDMARKS):
        du = (float(screen_arr[i, 0]) - half) * inv_s
        dv = (float(screen_arr[i, 1]) - half) * inv_s
        px = roi.cx + du * roi.ex_x + dv * roi.ey_x
        py = roi.cy + du * roi.ex_y + dv * roi.ey_y
        xyc[i, 0] = float(np.clip(px / fw, 0.0, 1.0))
        xyc[i, 1] = float(np.clip(py / fh, 0.0, 1.0))
        xyc[i, 2] = float(presence)

    return HandCandidate(
        xyc=xyc,
        handedness_hint=hint,
        handedness_score=h_score,
        det_score=float(presence),
    )


def _discover_builtin_mp_palm_tflite() -> Path | None:
    try:
        import mediapipe as mp

        candidate = (
            Path(mp.__file__).resolve().parent
            / "modules"
            / "palm_detection"
            / "palm_detection_lite.tflite"
        )
        if candidate.is_file():
            return candidate
    except Exception:
        return None
    return None


class NPUHandsPipeline:
    """TIDL NPU (veya CPU yedekli) tam MediaPipe Hands (Palm Det + Hand Landmark + Öz-Takip)."""

    def __init__(
        self,
        palm_model_path: Path | str | None = None,
        palm_artifacts_dir: Path | str | None = None,
        hand_model_path: Path | str | None = None,
        hand_artifacts_dir: Path | str | None = None,
        palm_score_thresh: float = 0.50,
        presence_thresh: float = 0.45,
        max_hands: int = 2,
        palm_recheck_interval: int = 1,
        num_threads: int = 2,
    ) -> None:
        self.palm_score_thresh = float(palm_score_thresh)
        self.presence_thresh = float(presence_thresh)
        self.max_hands = max(1, int(max_hands))
        self.palm_recheck_interval = max(1, int(palm_recheck_interval))

        p_path = Path(palm_model_path) if palm_model_path else _discover_builtin_mp_palm_tflite()
        p_art = Path(palm_artifacts_dir) if palm_artifacts_dir else None
        h_path = Path(hand_model_path) if hand_model_path else None
        h_art = Path(hand_artifacts_dir) if hand_artifacts_dir else None

        self._palm_runner = _HandLandmarkRunner(
            hand_model_path=p_path,
            hand_artifacts_dir=p_art,
            num_threads=num_threads,
        )
        self._hand_runner = _HandLandmarkRunner(
            hand_model_path=h_path,
            hand_artifacts_dir=h_art,
            num_threads=num_threads,
        )

        p_tag = self._palm_runner.exec_mode.replace("Hand:", "Palm:")
        h_tag = self._hand_runner.exec_mode
        self.exec_summary = f"{p_tag} + {h_tag}"
        self._tracked_rois: list[RotatedHandROI] = []
        self._frame_count: int = 0

    def reset(self) -> None:
        self._tracked_rois.clear()
        self._frame_count = 0

    def process(self, bgr_frame: np.ndarray) -> list[HandCandidate]:
        fh, fw = bgr_frame.shape[:2]
        active_rois: list[RotatedHandROI] = list(self._tracked_rois)

        # Takipte 2 el yoksa palm dedektörünü çalıştır (NPU'da ~6-10 ms!)
        need_palm = len(active_rois) < self.max_hands and (
            len(active_rois) == 0 or (self._frame_count % self.palm_recheck_interval == 0)
        )
        if need_palm and self._palm_runner.exec_mode != "none":
            p_tensor, lbox_meta = preprocess_palm_letterbox(
                bgr_frame,
                input_size=PALM_INPUT_SIZE,
                layout=self._palm_runner.layout,
            )
            p_outs = self._palm_runner.run(p_tensor)
            detected_rois = decode_palm_detections(
                p_outs,
                letterbox_meta=lbox_meta,
                frame_w=fw,
                frame_h=fh,
                score_thresh=self.palm_score_thresh,
                max_hands=self.max_hands,
            )
            for droi in detected_rois:
                if len(active_rois) >= self.max_hands:
                    break
                # Halihazırda takip edilen bir elle çakışıyorsa ekleme
                overlaps = any(
                    math.hypot(droi.cx - troi.cx, droi.cy - troi.cy) < 0.45 * max(droi.side, troi.side)
                    for troi in active_rois
                )
                if not overlaps:
                    active_rois.append(droi)

        candidates: list[HandCandidate] = []
        next_tracked: list[RotatedHandROI] = []

        if self._hand_runner.exec_mode != "none":
            for roi in active_rois[: self.max_hands]:
                h_tensor = preprocess_rotated_hand_crop(
                    bgr_frame,
                    roi,
                    input_size=HAND_INPUT_SIZE,
                    layout=self._hand_runner.layout,
                )
                h_outs = self._hand_runner.run(h_tensor)
                cand = parse_npu_hand_outputs(
                    h_outs,
                    roi=roi,
                    frame_w=fw,
                    frame_h=fh,
                    presence_thresh=self.presence_thresh,
                    input_size=HAND_INPUT_SIZE,
                )
                if cand is not None:
                    # İki ROI'nin aynı fiziksel ele yapışmasını engelle
                    w_px = (float(cand.xyc[0, 0]) * fw, float(cand.xyc[0, 1]) * fh)
                    dup = any(
                        math.hypot(
                            w_px[0] - float(prev.xyc[0, 0]) * fw,
                            w_px[1] - float(prev.xyc[0, 1]) * fh,
                        )
                        < 0.25 * roi.side
                        for prev in candidates
                    )
                    if not dup:
                        candidates.append(cand)
                        trk = compute_tracked_hand_roi(
                            cand.xyc, fw, fh, scale_factor=2.2, shift_y=-0.10
                        )
                        if trk is not None:
                            next_tracked.append(trk)

        self._tracked_rois = next_tracked
        self._frame_count += 1
        return candidates

    def close(self) -> None:
        self._tracked_rois.clear()
        self._palm_runner = None  # type: ignore[assignment]
        self._hand_runner = None  # type: ignore[assignment]
