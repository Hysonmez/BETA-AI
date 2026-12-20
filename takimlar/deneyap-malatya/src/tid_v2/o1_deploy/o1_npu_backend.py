"""T3 Gemstone O1 (AM67A / TIDL NPU) 53-eklem arka ucu (YOLOX-S-Pose + El Landmark)."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tid_v2.core.backends import LandmarkBackend, _canonicalize_mp_handedness
from tid_v2.core.hand_tracker import TwoHandTracker
from tid_v2.core.schema import (
    NUM_HAND_LANDMARKS,
    NUM_POSE_LANDMARKS,
    POSE_LEFT_ELBOW,
    POSE_LEFT_SHOULDER,
    POSE_LEFT_WRIST,
    POSE_RIGHT_ELBOW,
    POSE_RIGHT_SHOULDER,
    POSE_RIGHT_WRIST,
    FrameLandmarks,
    HandCandidate,
)

DEFAULT_YOLOX_POSE_DIR = Path("/opt/model_zoo/ONR-KD-7060-human-pose-yolox-s-640x640")


def preprocess_yolox_corner_letterbox(
    bgr_frame: np.ndarray, input_size: int = 640
) -> tuple[np.ndarray, float]:
    """Sol-üst hizalı kare letterbox ön işlemesi (param.yaml uyumlu, pad=114, NCHW float32)."""
    h, w = bgr_frame.shape[:2]
    scale = min(float(input_size) / float(w), float(input_size) / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(bgr_frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    nchw = np.transpose(canvas, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
    return np.ascontiguousarray(nchw), scale


def decode_yolox_pose_output(
    dets: np.ndarray | None,
    scale: float,
    frame_w: int,
    frame_h: int,
    score_thresh: float = 0.35,
    kp_thresh: float = 0.20,
) -> tuple[np.ndarray, float]:
    """YOLOX-S-Pose çıktısından en güvenilir kişinin COCO 0..10 eklemlerini [0,1] çıkarır."""
    pose_xyc = np.zeros((NUM_POSE_LANDMARKS, 3), dtype=np.float32)
    if dets is None or len(dets) == 0:
        return pose_xyc, 0.0

    best = np.asarray(dets[int(np.argmax(dets[:, 4]))], dtype=np.float32)
    person_conf = float(best[4])
    if person_conf < score_thresh or best.shape[0] < 6 + NUM_POSE_LANDMARKS * 3:
        return pose_xyc, person_conf

    kpts = best[6 : 6 + NUM_POSE_LANDMARKS * 3].reshape(NUM_POSE_LANDMARKS, 3)
    inv_scale = 1.0 / max(float(scale), 1e-6)
    fw = max(1.0, float(frame_w))
    fh = max(1.0, float(frame_h))

    for slot in range(NUM_POSE_LANDMARKS):
        conf = float(kpts[slot, 2])
        if conf >= kp_thresh:
            nx = float(np.clip((kpts[slot, 0] * inv_scale) / fw, 0.0, 1.0))
            ny = float(np.clip((kpts[slot, 1] * inv_scale) / fh, 0.0, 1.0))
            pose_xyc[slot, 0] = nx
            pose_xyc[slot, 1] = ny
            pose_xyc[slot, 2] = conf

    return pose_xyc, person_conf


def compute_hand_roi_box(
    pose_xyc: np.ndarray,
    elbow_slot: int,
    wrist_slot: int,
    frame_w: int,
    frame_h: int,
    kp_thresh: float = 0.20,
) -> tuple[int, int, int, int] | None:
    """Omuz genişliğine oranlı kare el kırpım kutusu (x1, y1, x2, y2) hesaplar."""
    wx_n, wy_n, wc = pose_xyc[wrist_slot]
    if float(wc) < kp_thresh:
        return None

    wx = float(wx_n) * float(frame_w)
    wy = float(wy_n) * float(frame_h)

    ex_n, ey_n, ec = pose_xyc[elbow_slot]
    if float(ec) >= kp_thresh:
        ex = float(ex_n) * float(frame_w)
        ey = float(ey_n) * float(frame_h)
        cx = wx + 0.35 * (wx - ex)
        cy = wy + 0.35 * (wy - ey)
    else:
        cx, cy = wx, wy

    l_sh = pose_xyc[POSE_LEFT_SHOULDER]
    r_sh = pose_xyc[POSE_RIGHT_SHOULDER]
    if float(l_sh[2]) >= kp_thresh and float(r_sh[2]) >= kp_thresh:
        sh_w = math.hypot(
            (float(l_sh[0]) - float(r_sh[0])) * float(frame_w),
            (float(l_sh[1]) - float(r_sh[1])) * float(frame_h),
        )
        side_len = max(88, min(260, int(round(0.90 * sh_w))))
    else:
        side_len = 136

    half = side_len * 0.5
    x1 = max(0, int(round(cx - half)))
    y1 = max(0, int(round(cy - half)))
    x2 = min(int(frame_w), int(round(cx + half)))
    y2 = min(int(frame_h), int(round(cy + half)))
    if (x2 - x1) < 16 or (y2 - y1) < 16:
        return None
    return (x1, y1, x2, y2)


def preprocess_hand_crop(
    bgr_frame: np.ndarray,
    roi: tuple[int, int, int, int],
    input_size: int = 224,
    layout: str = "NCHW",
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """El ROI'sini en-boy oranını koruyarak kare tuvale pad'ler ve 224x224 RGB /255 üretir."""
    x1, y1, x2, y2 = roi
    crop = bgr_frame[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    crop_side = max(ch, cw, 1)
    pad_x = (crop_side - cw) // 2
    pad_y = (crop_side - ch) // 2

    square = np.zeros((crop_side, crop_side, 3), dtype=np.uint8)
    square[pad_y : pad_y + ch, pad_x : pad_x + cw] = crop
    resized = cv2.resize(square, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / np.float32(255.0)

    if layout.upper() == "NCHW":
        tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
    else:
        tensor = rgb[np.newaxis, ...]
    return np.ascontiguousarray(tensor, dtype=np.float32), (pad_x, pad_y, crop_side)


def parse_hand_landmark_outputs(
    outputs: list[np.ndarray],
    roi: tuple[int, int, int, int],
    crop_meta: tuple[int, int, int],
    frame_w: int,
    frame_h: int,
    expected_side: str,
    presence_thresh: float = 0.45,
    input_size: int = 224,
) -> HandCandidate | None:
    """El landmark çıktılarını tam kare [0, 1] koordinatlarına geri eşleyip HandCandidate döndürür."""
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
            # Ekran koordinatları [0..224] bandında olduğu için world koordinatlarından (>2.0 ile) ayrılır
            if screen_arr is None and float(np.max(np.abs(a))) > 2.0:
                screen_arr = a.reshape(NUM_HAND_LANDMARKS, 3)
        elif a.size == 1:
            scalar_vals.append(float(np.squeeze(a)))

    if screen_arr is None:
        screen_arr = fallback_63
    if screen_arr is None:
        return None

    presence = scalar_vals[0] if scalar_vals else 1.0
    if presence < 0.0 or presence > 1.0:
        # Logit çıktısı gelirse sigmoid uygula
        presence = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, presence))))
    if presence < presence_thresh:
        return None

    pad_x, pad_y, crop_side = crop_meta
    rx1, ry1, _, _ = roi
    inv_in = 1.0 / float(input_size)
    fw = max(1.0, float(frame_w))
    fh = max(1.0, float(frame_h))

    xyc = np.zeros((NUM_HAND_LANDMARKS, 3), dtype=np.float32)
    for i in range(NUM_HAND_LANDMARKS):
        lx = float(screen_arr[i, 0])
        ly = float(screen_arr[i, 1])
        px = rx1 + (lx * inv_in) * float(crop_side) - float(pad_x)
        py = ry1 + (ly * inv_in) * float(crop_side) - float(pad_y)
        xyc[i, 0] = float(np.clip(px / fw, 0.0, 1.0))
        xyc[i, 1] = float(np.clip(py / fh, 0.0, 1.0))
        xyc[i, 2] = float(presence)

    return HandCandidate(
        xyc=xyc,
        handedness_hint=expected_side,
        handedness_score=0.55,
        det_score=float(presence),
    )


@dataclass(frozen=True)
class RotatedHandROI:
    """Önkol veya el iskeletiyle hizalanmış döndürülmüş kare el ROI tanımı."""

    cx: float
    cy: float
    side: float
    ex_x: float
    ex_y: float
    ey_x: float
    ey_y: float


def _basis_from_up_vec(dx: float, dy: float) -> tuple[float, float, float, float]:
    """Anatomik 'yukarı' vektörünü kırpımda -v (yukarı) eksenine eşleyen ortonormal taban (ex, ey)."""
    norm = math.hypot(dx, dy)
    if norm < 1e-5:
        ux, uy = 0.0, -1.0
    else:
        ux, uy = dx / norm, dy / norm
    ex_x, ex_y = -uy, ux
    ey_x, ey_y = -ux, -uy
    return ex_x, ex_y, ey_x, ey_y


def _shoulder_width_px(
    pose_xyc: np.ndarray, frame_w: int, frame_h: int, kp_thresh: float = 0.20
) -> float:
    l_sh = pose_xyc[POSE_LEFT_SHOULDER]
    r_sh = pose_xyc[POSE_RIGHT_SHOULDER]
    if float(l_sh[2]) >= kp_thresh and float(r_sh[2]) >= kp_thresh:
        w = math.hypot(
            (float(l_sh[0]) - float(r_sh[0])) * float(frame_w),
            (float(l_sh[1]) - float(r_sh[1])) * float(frame_h),
        )
        if math.isfinite(w) and w >= 20.0:
            return w
    return 150.0


def compute_pose_hand_roi(
    pose_xyc: np.ndarray,
    elbow_slot: int,
    wrist_slot: int,
    frame_w: int,
    frame_h: int,
    kp_thresh: float = 0.20,
) -> RotatedHandROI | None:
    """Dirsek->bilek yönüne göre hizalanmış başlangıç (bootstrap) el ROI'si hesaplar."""
    wx_n, wy_n, wc = pose_xyc[wrist_slot]
    if float(wc) < kp_thresh:
        return None

    fw = float(frame_w)
    fh = float(frame_h)
    wx = float(wx_n) * fw
    wy = float(wy_n) * fh
    sh_w = _shoulder_width_px(pose_xyc, frame_w, frame_h, kp_thresh=kp_thresh)

    ex_n, ey_n, ec = pose_xyc[elbow_slot]
    use_forearm = False
    dx, dy = 0.0, -1.0
    v_len = 0.0
    if float(ec) >= kp_thresh:
        dx = wx - float(ex_n) * fw
        dy = wy - float(ey_n) * fh
        v_len = math.hypot(dx, dy)
        if v_len >= max(8.0, 0.12 * sh_w):
            use_forearm = True

    if use_forearm:
        ux, uy = dx / v_len, dy / v_len
        advance = 0.35 * min(v_len, 0.70 * sh_w)
        cx = wx + advance * ux
        cy = wy + advance * uy
        ex_x, ex_y, ey_x, ey_y = _basis_from_up_vec(ux, uy)
    else:
        cx = wx
        cy = wy - 0.18 * sh_w
        ex_x, ex_y, ey_x, ey_y = _basis_from_up_vec(0.0, -1.0)

    side = float(np.clip(0.74 * sh_w, 96.0, 250.0))
    return RotatedHandROI(
        cx=float(cx),
        cy=float(cy),
        side=side,
        ex_x=ex_x,
        ex_y=ex_y,
        ey_x=ey_x,
        ey_y=ey_y,
    )


def compute_tracked_hand_roi(
    hand_xyc: np.ndarray,
    frame_w: int,
    frame_h: int,
    scale_factor: float = 2.2,
    shift_y: float = -0.10,
) -> RotatedHandROI | None:
    """Önceki karedeki 21 el ekleminden MediaPipe tarzı öz-takipli hizalı ROI üretir."""
    pts = np.empty((NUM_HAND_LANDMARKS, 2), dtype=np.float32)
    pts[:, 0] = hand_xyc[:, 0] * float(frame_w)
    pts[:, 1] = hand_xyc[:, 1] * float(frame_h)

    palm_top = 0.5 * (pts[9] + 0.5 * (pts[5] + pts[17]))
    up_x = float(palm_top[0] - pts[0, 0])
    up_y = float(palm_top[1] - pts[0, 1])
    ex_x, ex_y, ey_x, ey_y = _basis_from_up_vec(up_x, up_y)

    u = pts[:, 0] * ex_x + pts[:, 1] * ex_y
    v = pts[:, 0] * ey_x + pts[:, 1] * ey_y
    u_min, u_max = float(np.min(u)), float(np.max(u))
    v_min, v_max = float(np.min(v)), float(np.max(v))
    span = max(u_max - u_min, v_max - v_min)
    if not math.isfinite(span) or span < 6.0:
        return None

    u_c = 0.5 * (u_min + u_max)
    v_c = 0.5 * (v_min + v_max) + shift_y * span
    cx = u_c * ex_x + v_c * ey_x
    cy = u_c * ex_y + v_c * ey_y
    side = float(np.clip(scale_factor * span, 96.0, 360.0))

    return RotatedHandROI(
        cx=float(cx),
        cy=float(cy),
        side=side,
        ex_x=ex_x,
        ex_y=ex_y,
        ey_x=ey_x,
        ey_y=ey_y,
    )


def preprocess_rotated_hand_crop(
    bgr_frame: np.ndarray,
    roi: RotatedHandROI,
    input_size: int = 224,
    layout: str = "NHWC",
) -> np.ndarray:
    """Döndürülmüş el ROI'sini affine dönüşümle dikey 224x224 RGB /255 tensöre çevirir."""
    s = float(input_size) / max(float(roi.side), 1.0)
    half = 0.5 * float(input_size)
    tx = half - s * (roi.cx * roi.ex_x + roi.cy * roi.ex_y)
    ty = half - s * (roi.cx * roi.ey_x + roi.cy * roi.ey_y)
    m = np.array(
        [
            [s * roi.ex_x, s * roi.ex_y, tx],
            [s * roi.ey_x, s * roi.ey_y, ty],
        ],
        dtype=np.float32,
    )
    warped = cv2.warpAffine(
        bgr_frame,
        m,
        (int(input_size), int(input_size)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB).astype(np.float32) / np.float32(255.0)
    if layout.upper() == "NCHW":
        tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
    else:
        tensor = rgb[np.newaxis, ...]
    return np.ascontiguousarray(tensor, dtype=np.float32)


def parse_rotated_hand_landmark_outputs(
    outputs: list[np.ndarray],
    roi: RotatedHandROI,
    frame_w: int,
    frame_h: int,
    expected_side: str,
    presence_thresh: float = 0.45,
    input_size: int = 224,
) -> HandCandidate | None:
    """Döndürülmüş ROI çıktısını tam kare [0, 1] koordinatlarına ters-projekte eder."""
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

    presence = scalar_vals[0] if scalar_vals else 1.0
    if presence < 0.0 or presence > 1.0:
        presence = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, presence))))
    if presence < presence_thresh:
        return None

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
        handedness_hint=expected_side,
        handedness_score=0.65,
        det_score=float(presence),
    )


def _discover_builtin_mp_hand_tflite() -> Path | None:
    try:
        import mediapipe as mp

        candidate = Path(mp.__file__).resolve().parent / "modules" / "hand_landmark" / "hand_landmark_lite.tflite"
        if candidate.is_file():
            return candidate
    except Exception:
        return None
    return None


class _HandLandmarkRunner:
    """hand_landmark_lite modelini öncelikle ONNX TIDL NPU, yoksa ONNX/TFLite CPU ile koşturur."""

    def __init__(
        self,
        hand_model_path: Path | None = None,
        hand_artifacts_dir: Path | None = None,
        num_threads: int = 2,
    ) -> None:
        self._mode = "none"
        self._kind = "none"  # "onnx" | "tflite" | "none"
        self._layout = "NCHW"
        self._session: Any = None
        self._input_name: str = ""
        self._interpreter: Any = None
        self._in_det: dict[str, Any] = {}
        self._out_dets: list[dict[str, Any]] = []

        # 1) Açıkça verilmiş ONNX modeli (TIDL NPU varsa kullanır, yoksa ONNX CPU)
        if hand_model_path is not None and hand_model_path.is_file() and hand_model_path.suffix.lower() == ".onnx":
            self._init_onnx(hand_model_path, hand_artifacts_dir)
            return

        # 2) Açıkça verilmiş TFLite modeli veya MediaPipe içindeki yerleşik hand_landmark_lite.tflite
        tflite_candidate: Path | None = None
        if hand_model_path is not None and hand_model_path.is_file() and hand_model_path.suffix.lower() == ".tflite":
            tflite_candidate = hand_model_path
        else:
            tflite_candidate = _discover_builtin_mp_hand_tflite()

        if tflite_candidate is not None:
            self._init_tflite(tflite_candidate, num_threads=num_threads)

    def _init_onnx(self, onnx_path: Path, artifacts_dir: Path | None) -> None:
        import onnxruntime as ort

        providers: list[str] = []
        provider_options: list[dict[str, str]] = []
        if artifacts_dir is not None and artifacts_dir.is_dir() and any(artifacts_dir.iterdir()):
            providers.append("TIDLExecutionProvider")
            provider_options.append(
                {"artifacts_folder": str(artifacts_dir), "platform": "J7", "version": "8.2"}
            )
        providers.append("CPUExecutionProvider")
        provider_options.append({})

        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        sess = ort.InferenceSession(
            str(onnx_path),
            sess_options=so,
            providers=providers,
            provider_options=provider_options,
        )
        self._session = sess
        inp = sess.get_inputs()[0]
        self._input_name = inp.name
        shape = list(inp.shape)
        self._layout = "NCHW" if (len(shape) == 4 and shape[1] == 3) else "NHWC"
        self._kind = "onnx"
        active = sess.get_providers()
        self._mode = "Hand:NPU" if "TIDLExecutionProvider" in active else "Hand:ONNX-CPU"

    def _init_tflite(self, tflite_path: Path, num_threads: int) -> None:
        try:
            import tflite_runtime.interpreter as tflite  # type: ignore

            interp = tflite.Interpreter(model_path=str(tflite_path), num_threads=num_threads)
        except ImportError:
            import tensorflow as tf

            interp = tf.lite.Interpreter(model_path=str(tflite_path), num_threads=num_threads)

        interp.allocate_tensors()
        self._interpreter = interp
        self._in_det = interp.get_input_details()[0]
        self._out_dets = interp.get_output_details()
        shape = list(self._in_det["shape"])
        self._layout = "NCHW" if (len(shape) == 4 and shape[1] == 3) else "NHWC"
        self._kind = "tflite"
        self._mode = "Hand:TFLite-CPU"

    @property
    def exec_mode(self) -> str:
        return self._mode

    @property
    def layout(self) -> str:
        return self._layout

    def run(self, tensor: np.ndarray) -> list[np.ndarray]:
        if self._kind == "onnx":
            outs = self._session.run(None, {self._input_name: tensor})
            return [np.asarray(o, dtype=np.float32) for o in outs]
        if self._kind == "tflite":
            self._interpreter.set_tensor(self._in_det["index"], tensor.astype(self._in_det["dtype"]))
            self._interpreter.invoke()
            return [
                np.asarray(self._interpreter.get_tensor(d["index"]), dtype=np.float32)
                for d in self._out_dets
            ]
        return []


class _AdaptivePoseSmoother:
    """YOLOX-S-Pose kare-bazlı eklem titremesini hıza duyarlı bastıran yumuşatıcı."""

    def __init__(
        self,
        kp_thresh: float = 0.30,
        min_alpha: float = 0.22,
        max_alpha: float = 0.85,
        speed_ref: float = 0.12,
        deadzone: float = 0.012,
    ) -> None:
        self.kp_thresh = float(kp_thresh)
        self.min_alpha = float(min_alpha)
        self.max_alpha = float(max_alpha)
        self.speed_ref = max(float(speed_ref), 1e-4)
        self.deadzone = max(0.0, float(deadzone))
        self._state: np.ndarray | None = None

    def reset(self) -> None:
        self._state = None

    def smooth(self, pose_xyc: np.ndarray) -> np.ndarray:
        arr = np.asarray(pose_xyc, dtype=np.float32)
        if self._state is None or self._state.shape != arr.shape:
            self._state = np.zeros_like(arr, dtype=np.float32)

        out = np.zeros_like(arr, dtype=np.float32)
        for slot in range(arr.shape[0]):
            conf = float(arr[slot, 2])
            if conf < self.kp_thresh:
                self._state[slot] = 0.0
                continue
            prev_conf = float(self._state[slot, 2])
            if prev_conf < self.kp_thresh:
                self._state[slot] = arr[slot]
                out[slot] = arr[slot]
                continue
            dx = float(arr[slot, 0] - self._state[slot, 0])
            dy = float(arr[slot, 1] - self._state[slot, 1])
            disp = math.hypot(dx, dy)
            if disp < self.deadzone:
                nx = float(self._state[slot, 0])
                ny = float(self._state[slot, 1])
            else:
                ratio = min(1.0, disp / self.speed_ref)
                alpha = self.min_alpha + (self.max_alpha - self.min_alpha) * ratio
                nx = alpha * float(arr[slot, 0]) + (1.0 - alpha) * float(self._state[slot, 0])
                ny = alpha * float(arr[slot, 1]) + (1.0 - alpha) * float(self._state[slot, 1])
            self._state[slot, 0] = nx
            self._state[slot, 1] = ny
            self._state[slot, 2] = conf
            out[slot, 0] = nx
            out[slot, 1] = ny
            out[slot, 2] = conf
        return out


class O1NPUBackend(LandmarkBackend):
    """T3 Gemstone O1 için YOLOX-S-Pose (TIDL NPU) + El Landmark (Paralel MP Hands veya NPU/TFLite) arka ucu."""

    def __init__(
        self,
        pose_model_dir: Path | str = DEFAULT_YOLOX_POSE_DIR,
        palm_model_path: Path | str | None = None,
        palm_artifacts_dir: Path | str | None = None,
        hand_model_path: Path | str | None = None,
        hand_artifacts_dir: Path | str | None = None,
        hand_engine: str = "auto",
        mp_hand_size: tuple[int, int] = (320, 240),
        score_thresh: float = 0.35,
        kp_thresh: float = 0.28,
        arm_kp_thresh: float = 0.35,
        presence_thresh: float = 0.45,
        tracker: TwoHandTracker | None = None,
    ) -> None:
        import onnxruntime as ort

        self.score_thresh = float(score_thresh)
        self.kp_thresh = float(kp_thresh)
        self.arm_kp_thresh = float(arm_kp_thresh)
        self.presence_thresh = float(presence_thresh)
        self.mp_hand_size = (int(mp_hand_size[0]), int(mp_hand_size[1]))
        self.tracker = tracker if tracker is not None else TwoHandTracker()
        self._pose_smoother = _AdaptivePoseSmoother(kp_thresh=self.kp_thresh)

        pose_dir = Path(pose_model_dir)
        model_path = pose_dir / "model" / "yolox_s_pose_ti_lite_640_20220301_model.onnx"
        artifacts_dir = pose_dir / "artifacts"
        if not model_path.is_file():
            raise FileNotFoundError(f"YOLOX-S-Pose ONNX bulunamadı: {model_path}")

        pose_so = ort.SessionOptions()
        pose_so.intra_op_num_threads = 2
        self._pose_sess = ort.InferenceSession(
            str(model_path),
            sess_options=pose_so,
            providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
            provider_options=[
                {"artifacts_folder": str(artifacts_dir), "platform": "J7", "version": "8.2"},
                {},
            ],
        )
        self._pose_input_name = self._pose_sess.get_inputs()[0].name
        pose_mode = (
            "Pose:NPU"
            if "TIDLExecutionProvider" in self._pose_sess.get_providers()
            else "Pose:CPU"
        )

        # Varsayılan (auto): palm + hand NPU paketi varsa tam NPU (`npu_hands`),
        # yalnız hand modeli varsa `rotated_roi`, hiçbiri yoksa `mediapipe`
        has_palm_and_hand = (
            palm_model_path is not None
            and Path(palm_model_path).is_file()
            and hand_model_path is not None
            and Path(hand_model_path).is_file()
        )
        if hand_engine == "auto":
            if has_palm_and_hand:
                resolved_engine = "npu_hands"
            elif hand_model_path is not None:
                resolved_engine = "rotated_roi"
            else:
                resolved_engine = "mediapipe"
        else:
            resolved_engine = hand_engine
        if resolved_engine not in ("npu_hands", "rotated_roi", "mediapipe", "raw_roi"):
            raise ValueError(f"Geçersiz hand_engine: {hand_engine}")

        self._mp_hands: Any = None
        self._npu_hands: Any = None
        self._pool: ThreadPoolExecutor | None = None
        self._hand_runner: _HandLandmarkRunner | None = None
        self._hand_runner_r: _HandLandmarkRunner | None = None
        self._hand_runner_l: _HandLandmarkRunner | None = None
        self._prev_pose_xyc: np.ndarray | None = None
        self._tracked_roi: dict[str, RotatedHandROI | None] = {"Right": None, "Left": None}
        self._share_hand_runner = False

        if resolved_engine == "npu_hands":
            from tid_v2.o1_deploy.npu_hands import NPUHandsPipeline

            self._npu_hands = NPUHandsPipeline(
                palm_model_path=palm_model_path,
                palm_artifacts_dir=palm_artifacts_dir,
                hand_model_path=hand_model_path,
                hand_artifacts_dir=hand_artifacts_dir,
                palm_score_thresh=0.42,
                presence_thresh=self.presence_thresh,
                palm_recheck_interval=1,
                num_threads=2,
            )
            self.hand_engine = "npu_hands"
            self.exec_summary = f"{pose_mode} + {self._npu_hands.exec_summary}"
        elif resolved_engine == "mediapipe":
            import mediapipe as mp

            self._mp_hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=0,
                min_detection_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self._pool = ThreadPoolExecutor(max_workers=2)
            self.hand_engine = "mediapipe"
            self.exec_summary = f"{pose_mode} + Hand:MP-{self.mp_hand_size[0]}x{self.mp_hand_size[1]}"
        elif resolved_engine == "rotated_roi":
            h_path = Path(hand_model_path) if hand_model_path else None
            h_art = Path(hand_artifacts_dir) if hand_artifacts_dir else None
            runner_r = _HandLandmarkRunner(
                hand_model_path=h_path, hand_artifacts_dir=h_art, num_threads=2
            )
            if runner_r.exec_mode == "Hand:NPU":
                self._hand_runner_r = runner_r
                self._hand_runner_l = runner_r
                self._share_hand_runner = True
            else:
                self._hand_runner_r = runner_r
                self._hand_runner_l = _HandLandmarkRunner(
                    hand_model_path=h_path, hand_artifacts_dir=h_art, num_threads=2
                )
            self._pool = ThreadPoolExecutor(max_workers=3)
            self.hand_engine = "rotated_roi"
            short_mode = runner_r.exec_mode.split(":", 1)[-1]
            self.exec_summary = f"{pose_mode} + Hand:RotROI-{short_mode}"
        else:
            self._hand_runner = _HandLandmarkRunner(
                hand_model_path=Path(hand_model_path) if hand_model_path else None,
                hand_artifacts_dir=Path(hand_artifacts_dir) if hand_artifacts_dir else None,
                num_threads=2,
            )
            self.hand_engine = "raw_roi"
            self.exec_summary = f"{pose_mode} + {self._hand_runner.exec_mode}"

        self.last_right_roi: tuple[int, int, int, int] | None = None
        self.last_left_roi: tuple[int, int, int, int] | None = None
        self.last_person_conf: float = 0.0

    def reset(self) -> None:
        self.tracker.reset()
        self._pose_smoother.reset()
        if self._npu_hands is not None:
            self._npu_hands.reset()
        self.last_right_roi = None
        self.last_left_roi = None
        self.last_person_conf = 0.0
        self._prev_pose_xyc = None
        self._tracked_roi = {"Right": None, "Left": None}

    def _run_pose(self, bgr_frame: np.ndarray) -> tuple[np.ndarray, float]:
        fh, fw = bgr_frame.shape[:2]
        inp, scale = preprocess_yolox_corner_letterbox(bgr_frame, input_size=640)
        dets = self._pose_sess.run(None, {self._pose_input_name: inp})[0]
        pose_xyc, person_conf = decode_yolox_pose_output(
            dets,
            scale=scale,
            frame_w=fw,
            frame_h=fh,
            score_thresh=self.score_thresh,
            kp_thresh=self.kp_thresh,
        )
        # Koyu kıyafet/örtüşmede oluşan düşük güvenli hayalet dirsek/bilekleri maskele
        for arm_slot in (POSE_LEFT_ELBOW, POSE_RIGHT_ELBOW, POSE_LEFT_WRIST, POSE_RIGHT_WRIST):
            if float(pose_xyc[arm_slot, 2]) < self.arm_kp_thresh:
                pose_xyc[arm_slot] = 0.0
        pose_xyc = self._pose_smoother.smooth(pose_xyc)
        return pose_xyc, person_conf

    def _run_mp_hands(self, bgr_frame: np.ndarray) -> list[HandCandidate]:
        pw, ph = self.mp_hand_size
        work = (
            cv2.resize(bgr_frame, (pw, ph), interpolation=cv2.INTER_LINEAR)
            if (bgr_frame.shape[1] != pw or bgr_frame.shape[0] != ph)
            else bgr_frame
        )
        rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        hands_results = self._mp_hands.process(rgb)
        rgb.flags.writeable = True

        candidates: list[HandCandidate] = []
        if hands_results is not None and getattr(hands_results, "multi_hand_landmarks", None):
            handedness_list = getattr(hands_results, "multi_handedness", None) or []
            for idx, hand_lms in enumerate(hands_results.multi_hand_landmarks):
                xyc = np.zeros((NUM_HAND_LANDMARKS, 3), dtype=np.float32)
                for lm_i, lm in enumerate(hand_lms.landmark[:NUM_HAND_LANDMARKS]):
                    xyc[lm_i, 0] = float(lm.x)
                    xyc[lm_i, 1] = float(lm.y)
                    xyc[lm_i, 2] = 1.0
                hint: str | None = None
                h_score = 0.0
                if idx < len(handedness_list) and handedness_list[idx].classification:
                    cls_info = handedness_list[idx].classification[0]
                    hint = _canonicalize_mp_handedness(cls_info.label, input_is_mirrored=False)
                    h_score = float(getattr(cls_info, "score", 1.0))
                candidates.append(
                    HandCandidate(
                        xyc=xyc,
                        handedness_hint=hint,
                        handedness_score=h_score,
                        det_score=max(0.5, h_score),
                    )
                )
        return candidates

    def _run_rotated_hand(
        self,
        bgr_frame: np.ndarray,
        side: str,
        roi: RotatedHandROI | None,
        is_bootstrap: bool = False,
    ) -> HandCandidate | None:
        if roi is None:
            return None
        runner = self._hand_runner_r if side == "Right" else self._hand_runner_l
        if runner is None or runner.exec_mode == "none":
            return None
        fh, fw = bgr_frame.shape[:2]
        tensor = preprocess_rotated_hand_crop(
            bgr_frame, roi, input_size=224, layout=runner.layout
        )
        outs = runner.run(tensor)
        thresh = min(self.presence_thresh, 0.35) if is_bootstrap else self.presence_thresh
        return parse_rotated_hand_landmark_outputs(
            outs,
            roi=roi,
            frame_w=fw,
            frame_h=fh,
            expected_side=side,
            presence_thresh=thresh,
            input_size=224,
        )

    def _select_rotated_rois(
        self, pose_xyc: np.ndarray, fw: int, fh: int
    ) -> tuple[RotatedHandROI | None, RotatedHandROI | None]:
        roi_r = self._tracked_roi["Right"]
        if roi_r is None:
            roi_r = compute_pose_hand_roi(
                pose_xyc, POSE_RIGHT_ELBOW, POSE_RIGHT_WRIST, fw, fh, kp_thresh=self.kp_thresh
            )
        roi_l = self._tracked_roi["Left"]
        if roi_l is None:
            roi_l = compute_pose_hand_roi(
                pose_xyc, POSE_LEFT_ELBOW, POSE_LEFT_WRIST, fw, fh, kp_thresh=self.kp_thresh
            )
        return roi_r, roi_l

    def _validate_rotated_candidates(
        self,
        cand_map: dict[str, HandCandidate | None],
        pose_xyc: np.ndarray,
        fw: int,
        fh: int,
    ) -> list[HandCandidate]:
        sh_w = _shoulder_width_px(pose_xyc, fw, fh, kp_thresh=self.kp_thresh)
        wrist_slots = {"Right": POSE_RIGHT_WRIST, "Left": POSE_LEFT_WRIST}
        wrist_dists: dict[str, float] = {}

        for side in ("Right", "Left"):
            cand = cand_map.get(side)
            if cand is None:
                continue
            pw = pose_xyc[wrist_slots[side]]
            if float(pw[2]) >= self.kp_thresh:
                d = math.hypot(
                    (float(cand.xyc[0, 0]) - float(pw[0])) * float(fw),
                    (float(cand.xyc[0, 1]) - float(pw[1])) * float(fh),
                )
                wrist_dists[side] = d
                if d > 0.85 * sh_w:
                    cand_map[side] = None

        # İki ROI'nin aynı ele yapışmasını önleme (anti-merge)
        cr = cand_map.get("Right")
        cl = cand_map.get("Left")
        if cr is not None and cl is not None:
            pair_d = math.hypot(
                (float(cr.xyc[0, 0]) - float(cl.xyc[0, 0])) * float(fw),
                (float(cr.xyc[0, 1]) - float(cl.xyc[0, 1])) * float(fh),
            )
            if pair_d < 0.15 * sh_w:
                dr = wrist_dists.get("Right", 0.0)
                dl = wrist_dists.get("Left", 0.0)
                if dr >= dl and dr > 0.45 * sh_w:
                    cand_map["Right"] = None
                elif dl > dr and dl > 0.45 * sh_w:
                    cand_map["Left"] = None

        candidates: list[HandCandidate] = []
        for side in ("Right", "Left"):
            cand = cand_map.get(side)
            if cand is not None:
                self._tracked_roi[side] = compute_tracked_hand_roi(cand.xyc, fw, fh)
                candidates.append(cand)
            else:
                self._tracked_roi[side] = None
        return candidates

    def process(
        self, bgr_frame: np.ndarray, timestamp_sec: float | None = None
    ) -> FrameLandmarks:
        ts = time.perf_counter() if timestamp_sec is None else float(timestamp_sec)
        fh, fw = bgr_frame.shape[:2]

        if self._npu_hands is not None:
            # Tam NPU akışı: Pose (NPU) + Palm/Hand (NPU) sıralı ve çakışmasız çalışır
            pose_xyc, person_conf = self._run_pose(bgr_frame)
            candidates = self._npu_hands.process(bgr_frame)
            self.last_person_conf = person_conf
            self.last_right_roi = compute_hand_roi_box(
                pose_xyc, POSE_RIGHT_ELBOW, POSE_RIGHT_WRIST, fw, fh, kp_thresh=self.kp_thresh
            )
            self.last_left_roi = compute_hand_roi_box(
                pose_xyc, POSE_LEFT_ELBOW, POSE_LEFT_WRIST, fw, fh, kp_thresh=self.kp_thresh
            )
            frame_lms = self.tracker.assign(candidates, pose_xyc, ts)
            # NPU el bileği algılandıysa eksik kalan YOLOX bilek slotunu tutarlı biçimde tamamla
            if frame_lms.right_hand_present and float(frame_lms.pose_xyc[POSE_RIGHT_WRIST, 2]) < self.kp_thresh:
                frame_lms.pose_xyc[POSE_RIGHT_WRIST, 0] = frame_lms.right_hand_xyc[0, 0]
                frame_lms.pose_xyc[POSE_RIGHT_WRIST, 1] = frame_lms.right_hand_xyc[0, 1]
                frame_lms.pose_xyc[POSE_RIGHT_WRIST, 2] = max(0.55, float(frame_lms.right_hand_xyc[0, 2]))
            if frame_lms.left_hand_present and float(frame_lms.pose_xyc[POSE_LEFT_WRIST, 2]) < self.kp_thresh:
                frame_lms.pose_xyc[POSE_LEFT_WRIST, 0] = frame_lms.left_hand_xyc[0, 0]
                frame_lms.pose_xyc[POSE_LEFT_WRIST, 1] = frame_lms.left_hand_xyc[0, 1]
                frame_lms.pose_xyc[POSE_LEFT_WRIST, 2] = max(0.55, float(frame_lms.left_hand_xyc[0, 2]))
            return frame_lms

        if self._mp_hands is not None and self._pool is not None:
            # NPU Pose ve MediaPipe Hands aynı anda paralel çalışır (eğitimle %100 uyumlu el eklemleri!)
            fut_pose = self._pool.submit(self._run_pose, bgr_frame)
            fut_hands = self._pool.submit(self._run_mp_hands, bgr_frame)
            pose_xyc, person_conf = fut_pose.result()
            candidates = fut_hands.result()
            self.last_person_conf = person_conf
            self.last_right_roi = compute_hand_roi_box(
                pose_xyc, POSE_RIGHT_ELBOW, POSE_RIGHT_WRIST, fw, fh, kp_thresh=self.kp_thresh
            )
            self.last_left_roi = compute_hand_roi_box(
                pose_xyc, POSE_LEFT_ELBOW, POSE_LEFT_WRIST, fw, fh, kp_thresh=self.kp_thresh
            )
            frame_lms = self.tracker.assign(candidates, pose_xyc, ts)
            # NPU el bileği algılandıysa eksik kalan YOLOX bilek slotunu tutarlı biçimde tamamla
            if frame_lms.right_hand_present and float(frame_lms.pose_xyc[POSE_RIGHT_WRIST, 2]) < self.kp_thresh:
                frame_lms.pose_xyc[POSE_RIGHT_WRIST, 0] = frame_lms.right_hand_xyc[0, 0]
                frame_lms.pose_xyc[POSE_RIGHT_WRIST, 1] = frame_lms.right_hand_xyc[0, 1]
                frame_lms.pose_xyc[POSE_RIGHT_WRIST, 2] = max(0.55, float(frame_lms.right_hand_xyc[0, 2]))
            if frame_lms.left_hand_present and float(frame_lms.pose_xyc[POSE_LEFT_WRIST, 2]) < self.kp_thresh:
                frame_lms.pose_xyc[POSE_LEFT_WRIST, 0] = frame_lms.left_hand_xyc[0, 0]
                frame_lms.pose_xyc[POSE_LEFT_WRIST, 1] = frame_lms.left_hand_xyc[0, 1]
                frame_lms.pose_xyc[POSE_LEFT_WRIST, 2] = max(0.55, float(frame_lms.left_hand_xyc[0, 2]))
            return frame_lms

        if self.hand_engine == "rotated_roi" and self._pool is not None:
            boot_r = self._tracked_roi["Right"] is None
            boot_l = self._tracked_roi["Left"] is None
            if self._prev_pose_xyc is None:
                pose_xyc, person_conf = self._run_pose(bgr_frame)
                roi_r, roi_l = self._select_rotated_rois(pose_xyc, fw, fh)
                if self._share_hand_runner:
                    cand_r = self._run_rotated_hand(bgr_frame, "Right", roi_r, is_bootstrap=boot_r)
                    cand_l = self._run_rotated_hand(bgr_frame, "Left", roi_l, is_bootstrap=boot_l)
                else:
                    fut_r = self._pool.submit(
                        self._run_rotated_hand, bgr_frame, "Right", roi_r, boot_r
                    )
                    fut_l = self._pool.submit(
                        self._run_rotated_hand, bgr_frame, "Left", roi_l, boot_l
                    )
                    cand_r = fut_r.result()
                    cand_l = fut_l.result()
            else:
                roi_r, roi_l = self._select_rotated_rois(self._prev_pose_xyc, fw, fh)
                fut_pose = self._pool.submit(self._run_pose, bgr_frame)
                if self._share_hand_runner:
                    cand_r = self._run_rotated_hand(bgr_frame, "Right", roi_r, is_bootstrap=boot_r)
                    cand_l = self._run_rotated_hand(bgr_frame, "Left", roi_l, is_bootstrap=boot_l)
                else:
                    fut_r = self._pool.submit(
                        self._run_rotated_hand, bgr_frame, "Right", roi_r, boot_r
                    )
                    fut_l = self._pool.submit(
                        self._run_rotated_hand, bgr_frame, "Left", roi_l, boot_l
                    )
                    cand_r = fut_r.result()
                    cand_l = fut_l.result()
                pose_xyc, person_conf = fut_pose.result()

            self.last_person_conf = person_conf
            self.last_right_roi = compute_hand_roi_box(
                pose_xyc, POSE_RIGHT_ELBOW, POSE_RIGHT_WRIST, fw, fh, kp_thresh=self.kp_thresh
            )
            self.last_left_roi = compute_hand_roi_box(
                pose_xyc, POSE_LEFT_ELBOW, POSE_LEFT_WRIST, fw, fh, kp_thresh=self.kp_thresh
            )
            candidates = self._validate_rotated_candidates(
                {"Right": cand_r, "Left": cand_l}, pose_xyc, fw, fh
            )
            self._prev_pose_xyc = pose_xyc
            frame_lms = self.tracker.assign(candidates, pose_xyc, ts)
            # NPU el bileği algılandıysa eksik kalan YOLOX bilek slotunu tutarlı biçimde tamamla
            if frame_lms.right_hand_present and float(frame_lms.pose_xyc[POSE_RIGHT_WRIST, 2]) < self.kp_thresh:
                frame_lms.pose_xyc[POSE_RIGHT_WRIST, 0] = frame_lms.right_hand_xyc[0, 0]
                frame_lms.pose_xyc[POSE_RIGHT_WRIST, 1] = frame_lms.right_hand_xyc[0, 1]
                frame_lms.pose_xyc[POSE_RIGHT_WRIST, 2] = max(0.55, float(frame_lms.right_hand_xyc[0, 2]))
            if frame_lms.left_hand_present and float(frame_lms.pose_xyc[POSE_LEFT_WRIST, 2]) < self.kp_thresh:
                frame_lms.pose_xyc[POSE_LEFT_WRIST, 0] = frame_lms.left_hand_xyc[0, 0]
                frame_lms.pose_xyc[POSE_LEFT_WRIST, 1] = frame_lms.left_hand_xyc[0, 1]
                frame_lms.pose_xyc[POSE_LEFT_WRIST, 2] = max(0.55, float(frame_lms.left_hand_xyc[0, 2]))
            return frame_lms

        pose_xyc, person_conf = self._run_pose(bgr_frame)
        self.last_person_conf = person_conf

        right_roi = compute_hand_roi_box(
            pose_xyc, POSE_RIGHT_ELBOW, POSE_RIGHT_WRIST, fw, fh, kp_thresh=self.kp_thresh
        )
        left_roi = compute_hand_roi_box(
            pose_xyc, POSE_LEFT_ELBOW, POSE_LEFT_WRIST, fw, fh, kp_thresh=self.kp_thresh
        )
        self.last_right_roi = right_roi
        self.last_left_roi = left_roi

        candidates = []
        if self._hand_runner is not None and self._hand_runner.exec_mode != "none":
            for side, roi in (("Right", right_roi), ("Left", left_roi)):
                if roi is None:
                    continue
                crop_tensor, crop_meta = preprocess_hand_crop(
                    bgr_frame, roi, input_size=224, layout=self._hand_runner.layout
                )
                outs = self._hand_runner.run(crop_tensor)
                cand = parse_hand_landmark_outputs(
                    outs,
                    roi=roi,
                    crop_meta=crop_meta,
                    frame_w=fw,
                    frame_h=fh,
                    expected_side=side,
                    presence_thresh=self.presence_thresh,
                )
                if cand is not None:
                    candidates.append(cand)

        return self.tracker.assign(candidates, pose_xyc, ts)

    def close(self) -> None:
        if getattr(self, "_pool", None) is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        if getattr(self, "_mp_hands", None) is not None:
            self._mp_hands.close()
            self._mp_hands = None
        if getattr(self, "_npu_hands", None) is not None:
            self._npu_hands.close()
            self._npu_hands = None
        self._pose_sess = None
        self._hand_runner = None
        self._hand_runner_r = None
        self._hand_runner_l = None
