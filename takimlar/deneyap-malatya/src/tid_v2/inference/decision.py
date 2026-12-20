"""TİD v2 TFLite sınıflandırıcı ve çift modlu (Mod B / Mod A) karar motoru."""

from __future__ import annotations

import collections
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from tid_v2.core.features import (
    RawSequence,
    extract_sequence_features,
    sequence_quality_summary,
)
from tid_v2.core.motion_gate import MotionEndpointSegmenter, SlidingWindowBuffer
from tid_v2.core.schema import FrameLandmarks, get_display_name
from tid_v2.core.tflite_utils import (
    load_model_labels,
    load_tflite_interpreter,
    parse_tflite_output,
    prepare_tflite_input,
)


class SequencePredictor(Protocol):
    """Testlerde sahte sınıflandırıcı takabilmeye imkan veren ortak arayüz."""

    classes: list[str]
    display_names: dict[str, str]

    def predict_raw_sequence(self, raw: RawSequence) -> tuple[np.ndarray, float]: ...


@dataclass
class PredictionResult:
    """Her kare için karar motoru çıktısı."""

    label: str | None
    display_name: str
    confidence: float
    margin: float
    raw_label: str
    raw_confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)
    infer_ms: float = 0.0
    accepted: bool = False
    reject_reason: str | None = None
    gate_state: str = "IDLE"
    energy: float = 0.0
    segment_completed: bool = False
    segment_info: dict[str, Any] | None = None


class SequenceClassifier:
    """TFLite (INT8 veya Float32) TCN modelini ve etiketleri saran çıkarım sınıfı."""

    def __init__(
        self,
        model_path: Path | str,
        labels_path: Path | str,
        num_threads: int = 4,
        delegate_path: str | None = None,
        artifacts_dir: Path | str | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model dosyası bulunamadı: {self.model_path}")
        if not self.labels_path.is_file():
            raise FileNotFoundError(f"Etiket dosyası bulunamadı: {self.labels_path}")

        self.classes, self.display_names, self.labels_payload = load_model_labels(
            self.labels_path
        )
        self.interpreter, self.exec_mode = load_tflite_interpreter(
            self.model_path,
            num_threads=num_threads,
            delegate_path=delegate_path,
            artifacts_dir=artifacts_dir,
        )
        self._input_details = self.interpreter.get_input_details()[0]
        self._output_details = self.interpreter.get_output_details()[0]
        self.seq_len = int(self.labels_payload.get("target_seq_len", 32))
        self.feature_dim = int(self.labels_payload.get("feature_dim", 244))

    def predict_features(self, seq_txf: np.ndarray) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        inp = prepare_tflite_input(
            seq_txf,
            self._input_details,
            seq_len=self.seq_len,
            feature_dim=self.feature_dim,
        )
        self.interpreter.set_tensor(self._input_details["index"], inp)
        self.interpreter.invoke()
        raw_out = self.interpreter.get_tensor(self._output_details["index"])
        probs = parse_tflite_output(raw_out, self._output_details)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return probs, infer_ms

    def predict_raw_sequence(self, raw: RawSequence) -> tuple[np.ndarray, float]:
        feat = extract_sequence_features(raw, target_len=self.seq_len)
        return self.predict_features(feat)


class LiveDecisionEngine:
    """Hareket bitişinde karar (Mod B) ve kayan pencere (Mod A) karar motoru."""

    def __init__(
        self,
        classifier: SequencePredictor,
        mode: str = "endpoint",
        threshold: float = 0.75,
        min_margin: float = 0.18,
        hold_display_sec: float = 2.0,
        idle_class: str = "bos_bekleme",
        start_energy: float = 0.55,
        end_energy: float = 0.25,
        sliding_energy_thresh: float = 0.22,
        sliding_ema_alpha: float = 0.55,
        consecutive: int = 3,
        cooldown_sec: float = 1.5,
        max_history: int = 5,
        min_hand_ratio: float = 0.35,
        min_hand_frames: int = 4,
        require_hand_to_start: bool = True,
        settle_sec: float | None = None,
        hand_lost_sec: float = 0.30,
        segment_cooldown_sec: float = 0.25,
    ) -> None:
        if mode not in ("endpoint", "sliding"):
            raise ValueError(f"Geçersiz mod: {mode}. 'endpoint' veya 'sliding' olmalı.")

        self.classifier = classifier
        self.mode = mode
        self.threshold = float(threshold)
        self.min_margin = float(min_margin)
        self.hold_display_sec = float(hold_display_sec)
        self.idle_class = idle_class
        self.sliding_energy_thresh = float(sliding_energy_thresh)
        self.sliding_ema_alpha = float(sliding_ema_alpha)
        self.consecutive = max(1, int(consecutive))
        self.cooldown_sec = float(cooldown_sec)
        self.min_hand_ratio = float(min_hand_ratio)
        self.min_hand_frames = max(1, int(min_hand_frames))

        seg_kwargs: dict[str, Any] = {
            "start_energy": start_energy,
            "end_energy": end_energy,
            "require_hand_to_start": require_hand_to_start,
            "hand_lost_sec": hand_lost_sec,
            "cooldown_sec": segment_cooldown_sec,
        }
        if settle_sec is not None:
            seg_kwargs["settle_sec"] = float(settle_sec)
        self.segmenter = MotionEndpointSegmenter(**seg_kwargs)
        self.window_buffer = SlidingWindowBuffer()
        self.history: collections.deque[str] = collections.deque(maxlen=max_history)
        self.reset()

    def reset(self) -> None:
        self.segmenter.reset()
        self.window_buffer.reset()
        self._recent_preds: collections.deque[str] = collections.deque(
            maxlen=self.consecutive
        )
        self._ema_probs: np.ndarray | None = None
        self._last_probs: np.ndarray = np.zeros(len(self.classifier.classes), dtype=np.float32)
        self._last_raw_label: str = "-"
        self._last_raw_conf: float = 0.0
        self._last_margin: float = 0.0
        self._last_infer_ms: float = 0.0
        self._last_reject_reason: str | None = None
        self._last_accepted_label: str | None = None
        self._last_accepted_conf: float = 0.0
        self._hold_until_ts: float = -1e9
        self._cooldown_until_ts: float = -1e9

    def switch_mode(self, mode: str) -> None:
        if mode not in ("endpoint", "sliding"):
            raise ValueError(f"Geçersiz mod: {mode}")
        self.mode = mode
        self.reset()

    def _prob_dict(self, probs: np.ndarray) -> dict[str, float]:
        return {
            get_display_name(cls_name, self.classifier.display_names): float(probs[i])
            for i, cls_name in enumerate(self.classifier.classes)
        }

    def _top_stats(self, probs: np.ndarray) -> tuple[str, float, float]:
        order = np.argsort(probs)[::-1]
        top1_idx = int(order[0])
        top1_prob = float(probs[top1_idx])
        top2_prob = float(probs[int(order[1])]) if len(order) > 1 else 0.0
        return self.classifier.classes[top1_idx], top1_prob, max(0.0, top1_prob - top2_prob)

    def _active_hold(self, now_ts: float) -> tuple[str | None, str, float]:
        if self._last_accepted_label is not None and now_ts < self._hold_until_ts:
            return (
                self._last_accepted_label,
                get_display_name(self._last_accepted_label, self.classifier.display_names),
                self._last_accepted_conf,
            )
        return None, "Bekleniyor...", 0.0

    def _accept(self, label: str, conf: float, now_ts: float) -> None:
        self._last_accepted_label = label
        self._last_accepted_conf = conf
        self._hold_until_ts = now_ts + self.hold_display_sec
        self._last_reject_reason = None
        disp = get_display_name(label, self.classifier.display_names)
        self.history.append(disp)

    def update(self, frame: FrameLandmarks) -> PredictionResult:
        now_ts = float(frame.timestamp_sec)
        if self.mode == "endpoint":
            return self._update_endpoint(frame, now_ts)
        return self._update_sliding(frame, now_ts)

    def _update_endpoint(self, frame: FrameLandmarks, now_ts: float) -> PredictionResult:
        ev = self.segmenter.update(frame)
        accepted = False
        reject_reason = self._last_reject_reason
        segment_completed = False
        segment_info: dict[str, Any] | None = None

        if ev.completed_sequence is not None:
            segment_completed = True
            qsum = sequence_quality_summary(ev.completed_sequence)
            best_hand_ratio = max(
                float(qsum["right_hand_ratio"]),
                float(qsum["left_hand_ratio"]),
            )
            best_hand_frames = max(
                int(np.sum(ev.completed_sequence.right_hand_present)),
                int(np.sum(ev.completed_sequence.left_hand_present)),
            )
            if (
                best_hand_ratio < self.min_hand_ratio
                or best_hand_frames < self.min_hand_frames
            ):
                reject_reason = "no_hands"
                self._last_reject_reason = reject_reason
                segment_info = {
                    "num_frames": qsum["num_frames"],
                    "duration_sec": qsum["duration_sec"],
                    "mean_fps": qsum["mean_fps"],
                    "right_hand_ratio": qsum["right_hand_ratio"],
                    "left_hand_ratio": qsum["left_hand_ratio"],
                    "shoulder_valid_ratio": qsum["shoulder_valid_ratio"],
                    "raw_label": "-",
                    "raw_confidence": 0.0,
                    "margin": 0.0,
                    "accepted": False,
                    "reject_reason": reject_reason,
                }
            else:
                probs, infer_ms = self.classifier.predict_raw_sequence(ev.completed_sequence)
                self._last_probs = probs
                self._last_infer_ms = infer_ms
                raw_lbl, raw_conf, margin = self._top_stats(probs)
                self._last_raw_label = raw_lbl
                self._last_raw_conf = raw_conf
                self._last_margin = margin

                if raw_lbl == self.idle_class:
                    reject_reason = "idle_class"
                elif raw_conf < self.threshold:
                    reject_reason = "low_confidence"
                elif margin < self.min_margin:
                    reject_reason = "low_margin"
                else:
                    accepted = True
                    reject_reason = None
                    self._accept(raw_lbl, raw_conf, now_ts)
                self._last_reject_reason = reject_reason
                segment_info = {
                    "num_frames": qsum["num_frames"],
                    "duration_sec": qsum["duration_sec"],
                    "mean_fps": qsum["mean_fps"],
                    "right_hand_ratio": qsum["right_hand_ratio"],
                    "left_hand_ratio": qsum["left_hand_ratio"],
                    "shoulder_valid_ratio": qsum["shoulder_valid_ratio"],
                    "raw_label": raw_lbl,
                    "raw_confidence": round(float(raw_conf), 4),
                    "margin": round(float(margin), 4),
                    "accepted": accepted,
                    "reject_reason": reject_reason,
                }

        lbl, disp, conf = self._active_hold(now_ts)
        return PredictionResult(
            label=lbl,
            display_name=disp,
            confidence=conf,
            margin=self._last_margin,
            raw_label=self._last_raw_label,
            raw_confidence=self._last_raw_conf,
            probabilities=self._prob_dict(self._last_probs),
            infer_ms=self._last_infer_ms,
            accepted=accepted,
            reject_reason=reject_reason,
            gate_state=ev.state,
            energy=ev.energy,
            segment_completed=segment_completed,
            segment_info=segment_info,
        )

    def _update_sliding(self, frame: FrameLandmarks, now_ts: float) -> PredictionResult:
        ready, seq, energy = self.window_buffer.update(frame)
        accepted = False
        reject_reason = self._last_reject_reason
        gate_state = "ACTIVE" if energy >= self.sliding_energy_thresh else "IDLE"

        if ready and seq is not None and energy >= self.sliding_energy_thresh:
            probs, infer_ms = self.classifier.predict_raw_sequence(seq)
            if self._ema_probs is None:
                self._ema_probs = probs.copy()
            else:
                self._ema_probs = (
                    self.sliding_ema_alpha * probs
                    + (1.0 - self.sliding_ema_alpha) * self._ema_probs
                ).astype(np.float32)

            self._last_probs = self._ema_probs
            self._last_infer_ms = infer_ms
            raw_lbl, raw_conf, margin = self._top_stats(self._ema_probs)
            self._last_raw_label = raw_lbl
            self._last_raw_conf = raw_conf
            self._last_margin = margin

            if raw_lbl == self.idle_class:
                self._recent_preds.clear()
                reject_reason = "idle_class"
            elif raw_conf < self.threshold:
                self._recent_preds.clear()
                reject_reason = "low_confidence"
            elif margin < self.min_margin:
                self._recent_preds.clear()
                reject_reason = "low_margin"
            else:
                self._recent_preds.append(raw_lbl)
                if (
                    len(self._recent_preds) == self.consecutive
                    and all(p == raw_lbl for p in self._recent_preds)
                    and now_ts >= self._cooldown_until_ts
                ):
                    accepted = True
                    reject_reason = None
                    self._accept(raw_lbl, raw_conf, now_ts)
                    self._cooldown_until_ts = now_ts + self.cooldown_sec
                    self._recent_preds.clear()
                else:
                    reject_reason = "confirming" if now_ts >= self._cooldown_until_ts else "cooldown"
            self._last_reject_reason = reject_reason
        elif energy < self.sliding_energy_thresh:
            self._recent_preds.clear()

        if now_ts < self._cooldown_until_ts:
            gate_state = "COOLDOWN"

        lbl, disp, conf = self._active_hold(now_ts)
        return PredictionResult(
            label=lbl,
            display_name=disp,
            confidence=conf,
            margin=self._last_margin,
            raw_label=self._last_raw_label,
            raw_confidence=self._last_raw_conf,
            probabilities=self._prob_dict(self._last_probs),
            infer_ms=self._last_infer_ms,
            accepted=accepted,
            reject_reason=reject_reason,
            gate_state=gate_state,
            energy=energy,
        )
