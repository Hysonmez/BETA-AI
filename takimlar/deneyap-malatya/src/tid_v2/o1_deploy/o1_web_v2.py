"""T3 Gemstone O1 (NPU / Hibrit / MediaPipe) için TİD v2 MJPEG Web Arayüzü."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request
from werkzeug.serving import make_server

TID_EDGE_ROOT = Path(__file__).resolve().parents[2]
if str(TID_EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(TID_EDGE_ROOT))

from tid_v2.core.backends import LandmarkBackend, MediaPipeBackend
from tid_v2.core.schema import (
    POSE_LEFT_SHOULDER,
    POSE_RIGHT_SHOULDER,
    FrameLandmarks,
    get_display_name,
)
from tid_v2.core.viz import draw_frame_landmarks, open_camera
from tid_v2.inference.decision import LiveDecisionEngine, SequenceClassifier
from tid_v2.o1_deploy.hardware import HardwareController
from tid_v2.o1_deploy.o1_npu_backend import DEFAULT_YOLOX_POSE_DIR, O1NPUBackend

_TEAM_MODEL_DIR = TID_EDGE_ROOT.parent / "model"
_LATEST_DIR = (
    _TEAM_MODEL_DIR
    if (_TEAM_MODEL_DIR / "tid_v2_float32.tflite").is_file()
    else (TID_EDGE_ROOT / "tid_v2" / "artifacts" / "latest")
)
_NPU_HANDS_DIR = (
    _TEAM_MODEL_DIR
    if (_TEAM_MODEL_DIR / "palm_detection_lite.onnx").is_file()
    else (TID_EDGE_ROOT / "tid_v2" / "artifacts" / "npu_hands")
)
_FLOAT32_MODEL = _LATEST_DIR / "tid_v2_float32.tflite"
_INT8_MODEL = _LATEST_DIR / "tid_v2_int8.tflite"
DEFAULT_MODEL = _FLOAT32_MODEL if _FLOAT32_MODEL.is_file() else _INT8_MODEL
DEFAULT_LABELS = _LATEST_DIR / "labels.json"

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>T3 Gemstone O1 — TİD v2 Hareket Tanıma</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b0f17;
      --card: #131a26;
      --panel: #0f1622;
      --border: #232f44;
      --text: #e6edf7;
      --muted: #8b9bb4;
      --accent: #38bdf8;
      --green: #4ade80;
      --amber: #fbbf24;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 16px;
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 14px;
      padding: 12px 16px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
    }
    .header h1 { font-size: 1.08rem; font-weight: 600; }
    .badges { display: flex; gap: 8px; flex-wrap: wrap; }
    .badge {
      font-size: 0.8rem;
      padding: 4px 10px;
      border-radius: 999px;
      background: rgba(56, 189, 248, 0.14);
      color: var(--accent);
      border: 1px solid rgba(56, 189, 248, 0.35);
    }
    .badge.green {
      background: rgba(74, 222, 128, 0.14);
      color: var(--green);
      border-color: rgba(74, 222, 128, 0.35);
    }
    .grid {
      display: grid;
      grid-template-columns: minmax(320px, 2fr) minmax(300px, 1fr);
      gap: 16px;
      align-items: start;
    }
    @media (max-width: 920px) { .grid { grid-template-columns: 1fr; } }
    .video-card, .sidebar {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }
    .video-card img { display: block; width: 100%; height: auto; background: #000; }
    .sidebar { padding: 16px; display: flex; flex-direction: column; gap: 12px; }
    .box {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
    }
    .label-sm { font-size: 0.74rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .decision-val { font-size: 1.75rem; font-weight: 700; margin-top: 4px; color: var(--green); }
    .decision-val.waiting { color: var(--muted); }
    .history { font-size: 0.85rem; color: var(--amber); margin-top: 6px; min-height: 1.2em; }
    .controls { display: flex; gap: 8px; }
    button {
      flex: 1;
      cursor: pointer;
      padding: 9px 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #172133;
      color: var(--text);
      font-weight: 600;
      font-size: 0.85rem;
    }
    button.active {
      background: rgba(56, 189, 248, 0.22);
      border-color: var(--accent);
      color: #fff;
    }
    button.reset { background: #1e2430; color: var(--amber); }
    .metrics { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .metric { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 9px 10px; }
    .metric .val { font-size: 1.0rem; font-weight: 600; margin-top: 2px; }
    .bar-bg { height: 7px; background: #090d14; border-radius: 4px; overflow: hidden; margin-top: 4px; }
    .bar-fill { height: 100%; background: var(--accent); width: 0%; transition: width 0.08s linear; }
    .energy-fill { height: 100%; background: var(--green); width: 0%; transition: width 0.08s linear; }
    .probs { display: flex; flex-direction: column; gap: 7px; margin-top: 6px; }
    .prob-head { display: flex; justify-content: space-between; font-size: 0.84rem; }
    .hw-status {
      font-size: 0.84rem;
      color: var(--amber);
      padding: 8px 10px;
      background: rgba(251, 191, 36, 0.08);
      border: 1px solid rgba(251, 191, 36, 0.25);
      border-radius: 6px;
    }
  </style>
</head>
<body>
  <div class="header">
    <h1>T3 Gemstone O1 — TİD v2 (53 Eklem &amp; Hareket Dizisi)</h1>
    <div class="badges">
      <span class="badge green" id="backend-badge">Başlatılıyor...</span>
      <span class="badge" id="framing-badge">Omuz: - | Sağ: - | Sol: -</span>
      <span class="badge" id="gate-badge">BEKLEME</span>
    </div>
  </div>
  <div class="grid">
    <div class="video-card">
      <img src="/video_feed" alt="Canlı Kamera Akışı" />
    </div>
    <div class="sidebar">
      <div class="box">
        <div class="label-sm">Karar</div>
        <div class="decision-val waiting" id="decision">Bekleniyor...</div>
        <div class="history" id="history">Geçmiş: -</div>
      </div>
      <div class="controls">
        <button id="btn-endpoint" onclick="setMode('endpoint')">Mod B: Hareket Bitişi</button>
        <button id="btn-sliding" onclick="setMode('sliding')">Mod A: Kayan</button>
        <button class="reset" onclick="resetEngine()" style="flex:0.55;">Sıfırla</button>
      </div>
      <div class="controls">
        <button id="btn-view-skel" onclick="setView(true)">Sadece İskelet</button>
        <button id="btn-view-cam" onclick="setView(false)">Kamera + İskelet</button>
      </div>
      <div class="box">
        <div class="prob-head"><span class="label-sm">Hareket Enerjisi</span><span id="energy-val">0.00</span></div>
        <div class="bar-bg"><div class="energy-fill" id="energy-bar"></div></div>
      </div>
      <div class="metrics">
        <div class="metric"><div class="label-sm">Video / AI FPS</div><div class="val" id="fps-val">0.0 / 0.0</div></div>
        <div class="metric"><div class="label-sm">TCN Süresi</div><div class="val" id="infer-val">0.0 ms</div></div>
        <div class="metric"><div class="label-sm">Son Ham Tahmin</div><div class="val" id="raw-val">-</div></div>
        <div class="metric"><div class="label-sm">Marj / Güven</div><div class="val" id="margin-val">0.00</div></div>
      </div>
      <div class="hw-status" id="framing-warn" style="display:none;">Omuzlar görünmüyor — kameradan biraz uzaklaşın</div>
      <div class="hw-status" id="hw-status" style="display:none;">Donanım beklemede</div>
      <div class="box">
        <div class="label-sm" id="probs-title">Sınıf Olasılıkları</div>
        <div class="probs" id="probs"></div>
      </div>
    </div>
  </div>
  <script>
    async function setMode(mode) {
      await fetch('/api/mode', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({mode})
      });
      refreshStatus();
    }
    async function resetEngine() {
      await fetch('/api/reset', {method: 'POST'});
      refreshStatus();
    }
    async function setView(skeletonOnly) {
      await fetch('/api/view', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({skeleton_only: skeletonOnly})
      });
      refreshStatus();
    }
    async function refreshStatus() {
      try {
        const res = await fetch('/status');
        if (!res.ok) return;
        const d = await res.json();
        document.getElementById('backend-badge').textContent =
          (d.hw_mode && d.hw_mode !== 'none') ? `${d.exec_backend} | ${d.hw_mode}` : d.exec_backend;
        document.getElementById('framing-badge').textContent =
          `Omuz: ${d.shoulders_ok ? 'OK' : 'YOK'} | Sağ El: ${d.right_hand_ok ? 'OK' : '-'} | Sol El: ${d.left_hand_ok ? 'OK' : '-'}`;
        document.getElementById('framing-warn').style.display = d.shoulders_ok ? 'none' : 'block';
        document.getElementById('gate-badge').textContent = d.gate_state;
        document.getElementById('btn-endpoint').className = d.mode === 'endpoint' ? 'active' : '';
        document.getElementById('btn-sliding').className = d.mode === 'sliding' ? 'active' : '';
        document.getElementById('btn-view-skel').className = d.skeleton_only ? 'active' : '';
        document.getElementById('btn-view-cam').className = !d.skeleton_only ? 'active' : '';

        const decEl = document.getElementById('decision');
        if (d.label) {
          decEl.textContent = `${d.display_name} (%${(d.confidence * 100).toFixed(1)})`;
          decEl.className = 'decision-val';
        } else {
          decEl.textContent = 'Bekleniyor...';
          decEl.className = 'decision-val waiting';
        }
        document.getElementById('history').textContent = 'Geçmiş: ' + (d.history && d.history.length ? d.history.join(' → ') : '-');
        document.getElementById('energy-val').textContent = d.energy.toFixed(2);
        document.getElementById('energy-bar').style.width = `${Math.min(100, (d.energy / 2.5) * 100).toFixed(1)}%`;
        document.getElementById('fps-val').textContent = `${d.video_fps.toFixed(1)} / ${d.ai_fps.toFixed(1)}`;
        document.getElementById('infer-val').textContent = `${d.infer_ms.toFixed(2)} ms`;
        document.getElementById('raw-val').textContent = `${d.raw_label} (%${(d.raw_confidence * 100).toFixed(0)})`;
        document.getElementById('margin-val').textContent = `marj ${d.margin.toFixed(2)}`;
        const hwEl = document.getElementById('hw-status');
        if (d.hw_mode && d.hw_mode !== 'none') {
          hwEl.style.display = 'block';
          hwEl.textContent = d.hw_status;
        } else {
          hwEl.style.display = 'none';
        }

        const probsEl = document.getElementById('probs');
        const allEntries = Object.entries(d.probabilities || {});
        const showTopK = allEntries.length > 10;
        const entries = showTopK
          ? [...allEntries].sort((a, b) => b[1] - a[1]).slice(0, 6)
          : allEntries;
        const titleEl = document.getElementById('probs-title');
        if (titleEl) {
          titleEl.textContent = showTopK
            ? `En Yüksek 6 Olasılık (${allEntries.length} Kelime)`
            : `Sınıf Olasılıkları (${allEntries.length} Kelime)`;
        }
        if (probsEl.childElementCount !== entries.length) {
          probsEl.innerHTML = entries.map((_, i) => `
            <div>
              <div class="prob-head"><span id="pn-${i}">-</span><span id="pv-${i}">0%</span></div>
              <div class="bar-bg"><div class="bar-fill" id="pb-${i}"></div></div>
            </div>
          `).join('');
        }
        entries.forEach(([name, val], i) => {
          const pct = Math.max(0, Math.min(100, val * 100));
          const lbl = document.getElementById(`pn-${i}`);
          const txt = document.getElementById(`pv-${i}`);
          const bar = document.getElementById(`pb-${i}`);
          if (lbl) lbl.textContent = name;
          if (txt) txt.textContent = `${pct.toFixed(1)}%`;
          if (bar) bar.style.width = `${pct.toFixed(1)}%`;
        });
      } catch (e) {}
    }
    setInterval(refreshStatus, 140);
    refreshStatus();
  </script>
</body>
</html>
"""


class SharedWebState:
    """Kamera iş parçacığı, AI iş parçacığı ve Flask arasındaki paylaşımlı durum."""

    def __init__(
        self,
        exec_backend: str,
        hw_mode: str,
        mode: str,
        classes: list[str],
        display_names: dict[str, str],
        skeleton_only: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self._jpeg_cond = threading.Condition(self._lock)
        self._raw_cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()

        self.latest_jpeg: bytes | None = None
        self.jpeg_id: int = 0
        self.latest_raw_frame: np.ndarray | None = None
        self.raw_frame_id: int = 0
        self.latest_landmarks: FrameLandmarks | None = None

        self.pending_mode: str | None = None
        self.pending_reset: bool = False
        self.skeleton_only: bool = bool(skeleton_only)

        self.status: dict[str, Any] = {
            "exec_backend": exec_backend,
            "hw_mode": hw_mode,
            "hw_status": "Donanım beklemede",
            "mode": mode,
            "skeleton_only": bool(skeleton_only),
            "gate_state": "IDLE",
            "energy": 0.0,
            "label": None,
            "display_name": "Bekleniyor...",
            "confidence": 0.0,
            "raw_label": "-",
            "raw_confidence": 0.0,
            "margin": 0.0,
            "infer_ms": 0.0,
            "video_fps": 0.0,
            "ai_fps": 0.0,
            "shoulders_ok": False,
            "right_hand_ok": False,
            "left_hand_ok": False,
            "last_segment": None,
            "history": [],
            "probabilities": {
                get_display_name(c, display_names): 0.0 for c in classes
            },
        }

    def publish_raw_frame(self, frame: np.ndarray) -> None:
        with self._raw_cond:
            self.latest_raw_frame = frame
            self.raw_frame_id += 1
            self._raw_cond.notify_all()

    def wait_for_raw_frame(
        self, last_id: int, timeout: float = 0.5
    ) -> tuple[int, np.ndarray | None]:
        with self._raw_cond:
            if self.raw_frame_id == last_id and not self._stop_event.is_set():
                self._raw_cond.wait(timeout=timeout)
            return self.raw_frame_id, self.latest_raw_frame

    def get_latest_landmarks(self) -> FrameLandmarks | None:
        with self._lock:
            return self.latest_landmarks

    def update_ai(self, landmarks: FrameLandmarks, patch: dict[str, Any]) -> None:
        with self._lock:
            self.latest_landmarks = landmarks
            self.status.update(patch)

    def publish_jpeg(self, jpeg_bytes: bytes, video_fps: float) -> None:
        with self._jpeg_cond:
            self.latest_jpeg = jpeg_bytes
            self.jpeg_id += 1
            self.status["video_fps"] = round(video_fps, 2)
            self._jpeg_cond.notify_all()

    def wait_for_jpeg(self, last_id: int, timeout: float = 1.0) -> tuple[int, bytes | None]:
        with self._jpeg_cond:
            if self.jpeg_id == last_id and not self._stop_event.is_set():
                self._jpeg_cond.wait(timeout=timeout)
            return self.jpeg_id, self.latest_jpeg

    def request_mode(self, mode: str) -> None:
        with self._lock:
            self.pending_mode = mode
            self.status["mode"] = mode

    def request_reset(self) -> None:
        with self._lock:
            self.pending_reset = True

    def set_skeleton_only(self, skeleton_only: bool) -> None:
        with self._lock:
            self.skeleton_only = bool(skeleton_only)
            self.status["skeleton_only"] = bool(skeleton_only)

    def get_skeleton_only(self) -> bool:
        with self._lock:
            return self.skeleton_only

    def consume_commands(self) -> tuple[str | None, bool]:
        with self._lock:
            mode = self.pending_mode
            rst = self.pending_reset
            self.pending_mode = None
            self.pending_reset = False
            return mode, rst

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.status)

    def stop(self) -> None:
        self._stop_event.set()
        with self._jpeg_cond:
            self._jpeg_cond.notify_all()
        with self._raw_cond:
            self._raw_cond.notify_all()

    def is_stopped(self) -> bool:
        return self._stop_event.is_set()


def parse_args() -> argparse.Namespace:
    default_cam = 0 if sys.platform.startswith("win") else 2
    parser = argparse.ArgumentParser(
        description="T3 Gemstone O1 - TİD v2 MJPEG Web Sunucusu (NPU / Hibrit / MediaPipe)"
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "npu", "mediapipe"],
        default="auto",
        help="İskelet çıkarım arka ucu (varsayılan: auto)",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--pose-dir", type=Path, default=DEFAULT_YOLOX_POSE_DIR)
    parser.add_argument("--palm-model", type=Path, default=None)
    parser.add_argument("--palm-artifacts", type=Path, default=None)
    parser.add_argument("--hand-model", type=Path, default=None)
    parser.add_argument("--hand-artifacts", type=Path, default=None)
    parser.add_argument(
        "--hand-engine",
        choices=["auto", "npu_hands", "rotated_roi", "mediapipe", "raw_roi"],
        default="auto",
        help="NPU Pose ile el çıkarıcı seçimi (auto: NPU el paketi varsa npu_hands, yoksa mediapipe)",
    )
    parser.add_argument("--mp-width", type=int, default=320)
    parser.add_argument("--mp-height", type=int, default=240)
    parser.add_argument("--pose-interval", type=int, default=2)
    parser.add_argument("--mode", choices=["endpoint", "sliding"], default="endpoint")
    parser.add_argument("--camera", type=int, default=default_cam)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--cam-width", type=int, default=640)
    parser.add_argument("--cam-height", type=int, default=480)
    parser.add_argument("--jpeg-quality", type=int, default=65)
    parser.add_argument("--video-fps-limit", type=float, default=12.0)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--margin", type=float, default=0.22)
    parser.add_argument("--start-energy", type=float, default=0.78)
    parser.add_argument("--end-energy", type=float, default=0.55)
    parser.add_argument("--settle-sec", type=float, default=0.25)
    parser.add_argument("--hand-lost-sec", type=float, default=0.30)
    parser.add_argument("--cooldown", type=float, default=2.0)
    parser.add_argument("--hw-mode", choices=["none", "sim", "uart", "gpio"], default="none")
    parser.add_argument("--uart-port", type=str, default="/dev/ttyUSB0")
    parser.add_argument("--uart-baud", type=int, default=115200)
    parser.add_argument("--no-mirror-display", action="store_true")
    parser.add_argument(
        "--show-camera",
        action="store_true",
        help="Varsayılan Sadece İskelet yerine kamera arka planıyla başlatır",
    )
    return parser.parse_args()


def _discover_npu_hand_paths(
    args: argparse.Namespace,
) -> tuple[Path | None, Path | None, Path | None, Path | None]:
    palm_m = args.palm_model
    palm_a = args.palm_artifacts
    hand_m = args.hand_model
    hand_a = args.hand_artifacts

    if palm_m is None and (_NPU_HANDS_DIR / "palm_detection_lite.onnx").is_file():
        palm_m = _NPU_HANDS_DIR / "palm_detection_lite.onnx"
    if palm_a is None and (_NPU_HANDS_DIR / "palm_detection_onnx_artifacts").is_dir():
        palm_a = _NPU_HANDS_DIR / "palm_detection_onnx_artifacts"
    if hand_m is None and (_NPU_HANDS_DIR / "hand_landmark_lite.onnx").is_file():
        hand_m = _NPU_HANDS_DIR / "hand_landmark_lite.onnx"
    if hand_a is None and (_NPU_HANDS_DIR / "hand_landmark_onnx_artifacts").is_dir():
        hand_a = _NPU_HANDS_DIR / "hand_landmark_onnx_artifacts"
    return palm_m, palm_a, hand_m, hand_a


def _build_backend(args: argparse.Namespace) -> tuple[LandmarkBackend, str]:
    use_npu = args.backend == "npu" or (
        args.backend == "auto" and Path(args.pose_dir).is_dir()
    )
    if use_npu:
        palm_m, palm_a, hand_m, hand_a = _discover_npu_hand_paths(args)
        backend = O1NPUBackend(
            pose_model_dir=args.pose_dir,
            palm_model_path=palm_m,
            palm_artifacts_dir=palm_a,
            hand_model_path=hand_m,
            hand_artifacts_dir=hand_a,
            hand_engine=args.hand_engine,
            mp_hand_size=(args.mp_width, args.mp_height),
        )
        return backend, backend.exec_summary

    backend = MediaPipeBackend(
        pose_complexity=0,
        hand_complexity=0,
        input_is_mirrored=False,
        process_size=(args.mp_width, args.mp_height),
        pose_interval=args.pose_interval,
        parallel=True,
    )
    return backend, f"MediaPipe ({args.mp_width}x{args.mp_height}, int={args.pose_interval})"


def camera_worker(
    args: argparse.Namespace, state: SharedWebState, cap: cv2.VideoCapture
) -> None:
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)]
    min_dt = (1.0 / args.video_fps_limit) if args.video_fps_limit > 0 else 0.0
    mirror_display = not args.no_mirror_display
    fps_ema = 0.0
    last_encode = 0.0

    try:
        while not state.is_stopped():
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            # AI için ham (aynasız) kare yayınla
            state.publish_raw_frame(frame)

            now = time.perf_counter()
            if min_dt > 0.0 and (now - last_encode) < min_dt:
                continue

            lms = state.get_latest_landmarks()
            skel_only = state.get_skeleton_only()
            if lms is not None:
                display = draw_frame_landmarks(
                    frame,
                    lms,
                    mirror_display=mirror_display,
                    skeleton_only=skel_only,
                    fast_labels=True,
                )
            elif skel_only:
                h, w = frame.shape[:2]
                display = np.full((h, w, 3), (23, 15, 11), dtype=np.uint8)
                cv2.line(display, (w // 2, 0), (w // 2, h), (38, 30, 24), 1)
                cv2.line(display, (0, h // 2), (w, h // 2), (38, 30, 24), 1)
            else:
                display = cv2.flip(frame, 1) if mirror_display else frame

            ok, jpg = cv2.imencode(".jpg", display, encode_params)
            if not ok:
                continue

            if last_encode > 0.0:
                inst = 1.0 / max(1e-6, now - last_encode)
                fps_ema = inst if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst)
            last_encode = now
            state.publish_jpeg(jpg.tobytes(), fps_ema)
    finally:
        cap.release()


def ai_worker(
    args: argparse.Namespace,
    state: SharedWebState,
    backend: LandmarkBackend,
    engine: LiveDecisionEngine,
    hw: HardwareController,
) -> None:
    last_raw_id = 0
    ai_fps_ema = 0.0
    prev_wall = time.perf_counter()
    last_hw_label: str | None = None
    last_hw_ts: float = -1e9

    try:
        while not state.is_stopped():
            new_mode, do_reset = state.consume_commands()
            if new_mode is not None:
                engine.switch_mode(new_mode)
                backend.reset()
            if do_reset:
                engine.reset()
                backend.reset()

            raw_id, frame = state.wait_for_raw_frame(last_raw_id, timeout=0.5)
            if frame is None or raw_id == last_raw_id:
                continue
            last_raw_id = raw_id

            now = time.perf_counter()
            landmarks = backend.process(frame, timestamp_sec=now)
            result = engine.update(landmarks)

            if result.segment_completed and result.segment_info:
                si = result.segment_info
                status_tag = (
                    "ACCEPTED"
                    if si["accepted"]
                    else f"REJECTED({si['reject_reason']})"
                )
                print(
                    f"[SEGMENT] frames={si['num_frames']} dur={si['duration_sec']:.2f}s "
                    f"fps={si['mean_fps']:.1f} r_hand={si['right_hand_ratio']*100:.0f}% "
                    f"l_hand={si['left_hand_ratio']*100:.0f}% "
                    f"sh={si['shoulder_valid_ratio']*100:.0f}% -> "
                    f"{si['raw_label']} (%{si['raw_confidence']*100:.1f}, "
                    f"marj={si['margin']:.2f}) {status_tag}",
                    flush=True,
                )

            if result.accepted and result.label is not None:
                print(
                    f"[KARAR] {result.display_name} (%{result.confidence * 100:.1f} | "
                    f"marj={result.margin:.2f} | {result.infer_ms:.1f}ms)",
                    flush=True,
                )
                if result.label != last_hw_label or (now - last_hw_ts) >= args.cooldown:
                    if hw.trigger(result.label):
                        last_hw_label = result.label
                        last_hw_ts = now

            shoulders_ok = bool(
                float(landmarks.pose_xyc[POSE_LEFT_SHOULDER, 2]) >= 0.15
                and float(landmarks.pose_xyc[POSE_RIGHT_SHOULDER, 2]) >= 0.15
            )
            dt = max(1e-6, now - prev_wall)
            prev_wall = now
            inst = 1.0 / dt
            ai_fps_ema = inst if ai_fps_ema == 0.0 else (0.85 * ai_fps_ema + 0.15 * inst)

            patch: dict[str, Any] = {
                "mode": engine.mode,
                "gate_state": result.gate_state,
                "energy": round(float(result.energy), 3),
                "label": result.label,
                "display_name": result.display_name,
                "confidence": round(float(result.confidence), 4),
                "raw_label": result.raw_label,
                "raw_confidence": round(float(result.raw_confidence), 4),
                "margin": round(float(result.margin), 4),
                "infer_ms": round(float(result.infer_ms), 2),
                "ai_fps": round(ai_fps_ema, 2),
                "shoulders_ok": shoulders_ok,
                "right_hand_ok": bool(landmarks.right_hand_present),
                "left_hand_ok": bool(landmarks.left_hand_present),
                "hw_status": hw.last_status,
                "history": list(engine.history),
                "probabilities": result.probabilities,
            }
            if result.segment_completed and result.segment_info is not None:
                patch["last_segment"] = result.segment_info
            state.update_ai(landmarks, patch)
    finally:
        backend.close()
        hw.close()


def create_app(state: SharedWebState) -> Flask:
    """Flask web uygulamasını oluşturur (birim testlerde doğrudan test_client ile kullanılır)."""
    app = Flask(__name__)

    @app.route("/")
    def index() -> str:
        return render_template_string(HTML_TEMPLATE)

    @app.route("/status")
    def status() -> Response:
        return jsonify(state.get_status())

    @app.route("/api/mode", methods=["POST"])
    def set_mode() -> tuple[Response, int]:
        payload = request.get_json(silent=True) or {}
        mode = str(payload.get("mode", "")).strip()
        if mode not in ("endpoint", "sliding"):
            return jsonify({"error": "mode 'endpoint' veya 'sliding' olmalı"}), 400
        state.request_mode(mode)
        return jsonify({"ok": True, "mode": mode}), 200

    @app.route("/api/reset", methods=["POST"])
    def reset() -> Response:
        state.request_reset()
        return jsonify({"ok": True})

    @app.route("/api/view", methods=["POST"])
    def set_view() -> Response:
        payload = request.get_json(silent=True) or {}
        skel = bool(payload.get("skeleton_only", True))
        state.set_skeleton_only(skel)
        return jsonify({"ok": True, "skeleton_only": skel})

    @app.route("/video_feed")
    def video_feed() -> Response:
        def generate():
            last_id = 0
            while not state.is_stopped():
                jid, jpg = state.wait_for_jpeg(last_id, timeout=1.0)
                if jpg is None or jid == last_id:
                    continue
                last_id = jid
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


def main() -> None:
    args = parse_args()
    classifier = SequenceClassifier(args.model, args.labels)
    engine = LiveDecisionEngine(
        classifier=classifier,
        mode=args.mode,
        threshold=args.threshold,
        min_margin=args.margin,
        start_energy=args.start_energy,
        end_energy=args.end_energy,
        settle_sec=args.settle_sec,
        hand_lost_sec=args.hand_lost_sec,
        segment_cooldown_sec=0.20,
    )
    cap, _ = open_camera(args.camera, args.cam_width, args.cam_height)
    try:
        backend, exec_backend = _build_backend(args)
    except Exception:
        cap.release()
        raise
    hw = HardwareController(
        mode=args.hw_mode, uart_port=args.uart_port, uart_baud=args.uart_baud
    )

    state = SharedWebState(
        exec_backend=exec_backend,
        hw_mode=hw.mode,
        mode=engine.mode,
        classes=classifier.classes,
        display_names=classifier.display_names,
        skeleton_only=not args.show_camera,
    )
    cam_t = threading.Thread(target=camera_worker, args=(args, state, cap), daemon=True)
    ai_t = threading.Thread(
        target=ai_worker, args=(args, state, backend, engine, hw), daemon=True
    )
    cam_t.start()
    ai_t.start()

    print(
        f"[BAŞLATILDI] http://{args.host}:{args.port} | "
        f"Backend={exec_backend} | Mod={engine.mode} | HW={hw.mode}",
        flush=True,
    )
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    app = create_app(state)
    server = make_server(args.host, args.port, app, threaded=True)

    shutting_down = False

    def _handle_shutdown(signum: int, _frame: Any) -> None:
        nonlocal shutting_down
        if shutting_down:
            return
        shutting_down = True
        print(f"[KAPATILIYOR] Sinyal alındı ({signum}), NPU kaynakları serbest bırakılıyor...", flush=True)
        state.stop()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_shutdown)
    signal.signal(signal.SIGINT, _handle_shutdown)
    try:
        server.serve_forever()
    finally:
        state.stop()
        cam_t.join(timeout=3.0)
        ai_t.join(timeout=4.0)
        server.server_close()


if __name__ == "__main__":
    main()
