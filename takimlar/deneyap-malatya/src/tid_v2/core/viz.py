"""TİD v2 kamera yardımcıları, Türkçe UTF-8 metin ve 53-eklem iskelet çizimi."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tid_v2.core.schema import (
    HAND_CONNECTIONS,
    HEAD_CONNECTIONS,
    HEAD_SLOTS,
    NUM_HAND_LANDMARKS,
    NUM_POSE_LANDMARKS,
    POSE_LEFT_SHOULDER,
    POSE_RIGHT_SHOULDER,
    UPPER_BODY_CONNECTIONS,
    FrameLandmarks,
)

TextItem = tuple[
    str, tuple[int, int], int, tuple[int, int, int], tuple[int, int, int] | None
]

_FONT_CACHE: dict[int, Any] = {}
_FONT_SEARCH_PATHS: tuple[str, ...] = (
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
)
_TR_TO_ASCII = str.maketrans("çÇğĞıİöÖşŞüÜ", "cCgGiIoOsSuU")


def open_camera(
    preferred_index: int = 0, width: int = 640, height: int = 480, fps: int = 30
) -> tuple[cv2.VideoCapture, int]:
    """Platforma uygun backend ile kamerayı açar ve ilk karelerin geldiğini doğrular."""
    candidates: list[int] = []
    for idx in (preferred_index, 0, 1):
        if idx not in candidates:
            candidates.append(idx)

    if sys.platform.startswith("win"):
        backend_attempts = [(cv2.CAP_DSHOW, "CAP_DSHOW"), (cv2.CAP_ANY, "CAP_ANY")]
    elif sys.platform.startswith("linux"):
        backend_attempts = [(cv2.CAP_V4L2, "CAP_V4L2"), (cv2.CAP_ANY, "CAP_ANY")]
    else:
        backend_attempts = [(cv2.CAP_ANY, "CAP_ANY")]

    for idx in candidates:
        for backend, backend_name in backend_attempts:
            cap = (
                cv2.VideoCapture(idx, backend)
                if backend != cv2.CAP_ANY
                else cv2.VideoCapture(idx)
            )
            if not cap.isOpened():
                cap.release()
                continue

            if backend == cv2.CAP_V4L2:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
                if fps > 0:
                    cap.set(cv2.CAP_PROP_FPS, int(fps))
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            else:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
                if fps > 0:
                    cap.set(cv2.CAP_PROP_FPS, int(fps))

            got_frame = False
            for _ in range(5):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    got_frame = True
                    break
                time.sleep(0.05)

            if got_frame:
                act_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                act_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                act_fps = float(cap.get(cv2.CAP_PROP_FPS))
                print(
                    f"[BİLGİ] Kamera açıldı (indeks: {idx}, arka uç: {backend_name}, "
                    f"{act_w}x{act_h} @ {act_fps:.1f} FPS).",
                    flush=True,
                )
                return cap, idx

            cap.release()

    raise RuntimeError(f"Kamera açılamadı (denenen indeksler: {candidates}).")


def _get_pillow_font(font_size: int) -> Any:
    """Türkçe karakterleri destekleyen TrueType yazı tipini önbellekli yükler."""
    if font_size in _FONT_CACHE:
        return _FONT_CACHE[font_size]

    from PIL import ImageFont

    font = None
    for font_path in _FONT_SEARCH_PATHS:
        if Path(font_path).is_file():
            try:
                font = ImageFont.truetype(font_path, font_size)
                break
            except OSError:
                continue

    if font is None:
        font = ImageFont.load_default()
    _FONT_CACHE[font_size] = font
    return font


def draw_turkish_texts(image: np.ndarray, items: list[TextItem]) -> np.ndarray:
    """Birden fazla Türkçe UTF-8 metni tek BGR->PIL->BGR dönüşümüyle çizer."""
    if not items:
        return image

    try:
        from PIL import Image, ImageDraw

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_img)

        for text, pos, font_size, color, bg_color in items:
            x, y = int(pos[0]), int(pos[1])
            font = _get_pillow_font(font_size)
            if bg_color is not None:
                bbox = draw.textbbox((x, y), text, font=font)
                pad_x, pad_y = 6, 4
                bg_rgb = (bg_color[2], bg_color[1], bg_color[0])
                draw.rectangle(
                    [bbox[0] - pad_x, bbox[1] - pad_y, bbox[2] + pad_x, bbox[3] + pad_y],
                    fill=bg_rgb,
                )
            color_rgb = (color[2], color[1], color[0])
            draw.text((x, y), text, font=font, fill=color_rgb)

        return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        out = image.copy()
        for text, pos, font_size, color, bg_color in items:
            x, y = int(pos[0]), int(pos[1])
            ascii_text = text.translate(_TR_TO_ASCII)
            scale = max(0.45, font_size / 32.0)
            thickness = max(1, int(round(scale * 1.8)))
            if bg_color is not None:
                (tw, th), baseline = cv2.getTextSize(
                    ascii_text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
                )
                cv2.rectangle(
                    out,
                    (x - 6, y - 6),
                    (x + tw + 6, y + th + baseline + 6),
                    bg_color,
                    -1,
                )
            cv2.putText(
                out,
                ascii_text,
                (x, y + font_size),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                thickness,
                cv2.LINE_AA,
            )
        return out


def draw_turkish_text(
    image: np.ndarray,
    text: str,
    pos: tuple[int, int],
    font_size: int = 24,
    color: tuple[int, int, int] = (255, 255, 255),
    bg_color: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """BGR görüntüsüne tek bir Türkçe UTF-8 metin çizer."""
    return draw_turkish_texts(image, [(text, pos, font_size, color, bg_color)])


def _to_pixel(
    x_norm: float, y_norm: float, width: int, height: int, mirror_display: bool
) -> tuple[int, int]:
    x = (1.0 - float(x_norm)) if mirror_display else float(x_norm)
    px = int(round(np.clip(x, 0.0, 1.0) * (width - 1)))
    py = int(round(np.clip(float(y_norm), 0.0, 1.0) * (height - 1)))
    return px, py


def _draw_single_hand(
    canvas: np.ndarray,
    hand_xyc: np.ndarray,
    color: tuple[int, int, int],
    width: int,
    height: int,
    mirror_display: bool,
) -> tuple[int, int]:
    pts = [
        _to_pixel(hand_xyc[i, 0], hand_xyc[i, 1], width, height, mirror_display)
        for i in range(NUM_HAND_LANDMARKS)
    ]
    for i1, i2 in HAND_CONNECTIONS:
        cv2.line(canvas, pts[i1], pts[i2], color, 2, cv2.LINE_AA)
    for i, pt in enumerate(pts):
        radius = 5 if i == 0 else (4 if i in (4, 8, 12, 16, 20) else 3)
        cv2.circle(canvas, pt, radius, color, -1, cv2.LINE_AA)
    return pts[0]


def draw_frame_landmarks(
    bgr_frame: np.ndarray,
    landmarks: FrameLandmarks,
    mirror_display: bool = True,
    pose_conf_thresh: float = 0.15,
    skeleton_only: bool = False,
    fast_labels: bool = False,
) -> np.ndarray:
    """53 eklemi kare veya siyah tuval üzerine çizer; mirror_display=True iken aynalı önizleme üretir."""
    h, w = bgr_frame.shape[:2]
    if skeleton_only:
        canvas = np.full((h, w, 3), (23, 15, 11), dtype=np.uint8)
        cv2.line(canvas, (w // 2, 0), (w // 2, h), (38, 30, 24), 1)
        cv2.line(canvas, (0, h // 2), (w, h // 2), (38, 30, 24), 1)
    else:
        canvas = cv2.flip(bgr_frame, 1) if mirror_display else bgr_frame.copy()

    pose_pts: dict[int, tuple[int, int]] = {}
    for slot in range(NUM_POSE_LANDMARKS):
        x, y, conf = landmarks.pose_xyc[slot]
        if float(conf) >= pose_conf_thresh:
            pose_pts[slot] = _to_pixel(x, y, w, h, mirror_display)

    for i1, i2 in UPPER_BODY_CONNECTIONS:
        if i1 in pose_pts and i2 in pose_pts:
            cv2.line(canvas, pose_pts[i1], pose_pts[i2], (235, 195, 70), 2, cv2.LINE_AA)

    for i1, i2 in HEAD_CONNECTIONS:
        if i1 in pose_pts and i2 in pose_pts:
            cv2.line(canvas, pose_pts[i1], pose_pts[i2], (0, 235, 255), 2, cv2.LINE_AA)

    for slot, pt in pose_pts.items():
        if slot in HEAD_SLOTS:
            color = (0, 240, 255)
        elif slot in (POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER):
            color = (0, 210, 255)
        else:
            color = (255, 190, 60)
        cv2.circle(canvas, pt, 5, color, -1, cv2.LINE_AA)

    label_items: list[TextItem] = []
    if landmarks.right_hand_present:
        wrist_pt = _draw_single_hand(
            canvas, landmarks.right_hand_xyc, (60, 235, 110), w, h, mirror_display
        )
        lx = max(6, min(w - 110, wrist_pt[0] - 35))
        ly = max(18, min(h - 10, wrist_pt[1] + 18))
        if fast_labels:
            cv2.putText(
                canvas, "Sag (R)", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 235, 110), 2, cv2.LINE_AA
            )
        else:
            label_items.append(
                ("Sağ El (R)", (lx, max(6, wrist_pt[1] + 10)), 15, (60, 235, 110), (15, 20, 25))
            )

    if landmarks.left_hand_present:
        wrist_pt = _draw_single_hand(
            canvas, landmarks.left_hand_xyc, (50, 175, 255), w, h, mirror_display
        )
        lx = max(6, min(w - 110, wrist_pt[0] - 35))
        ly = max(18, min(h - 10, wrist_pt[1] + 18))
        if fast_labels:
            cv2.putText(
                canvas, "Sol (L)", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 175, 255), 2, cv2.LINE_AA
            )
        else:
            label_items.append(
                ("Sol El (L)", (lx, max(6, wrist_pt[1] + 10)), 15, (50, 175, 255), (15, 20, 25))
            )

    if label_items:
        canvas = draw_turkish_texts(canvas, label_items)
    return canvas


def render_skeleton_canvas(
    raw: Any,
    frame_idx: int,
    width: int = 640,
    height: int = 480,
    mirror_display: bool = True,
) -> np.ndarray:
    """RawSequence içindeki tek bir kareyi siyah tuval üzerine 53-eklem iskelet olarak çizer."""
    idx = max(0, min(int(frame_idx), raw.num_frames - 1))
    fl = FrameLandmarks(
        timestamp_sec=float(raw.timestamps[idx]),
        pose_xyc=raw.pose_xyc[idx],
        right_hand_xyc=raw.right_hand_xyc[idx],
        left_hand_xyc=raw.left_hand_xyc[idx],
        right_hand_present=bool(raw.right_hand_present[idx]),
        left_hand_present=bool(raw.left_hand_present[idx]),
    )
    canvas = np.zeros((int(height), int(width), 3), dtype=np.uint8)
    cv2.line(canvas, (width // 2, 0), (width // 2, height), (28, 34, 46), 1)
    cv2.line(canvas, (0, height // 2), (width, height // 2), (28, 34, 46), 1)
    return draw_frame_landmarks(canvas, fl, mirror_display=mirror_display)
