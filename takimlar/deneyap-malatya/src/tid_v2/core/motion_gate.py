"""Gerçek zamanlı hareket enerjisi kapısı (Mod B: Bitiş Segmentleyici, Mod A: Kayan Pencere)."""

from __future__ import annotations

import collections
from dataclasses import dataclass

import numpy as np

from tid_v2.core.features import RawSequence, frames_to_raw_sequence
from tid_v2.core.schema import (
    DEFAULT_SLIDING_WINDOW_SEC,
    MAX_GESTURE_SEC,
    MIN_GESTURE_SEC,
    POSE_LEFT_SHOULDER,
    POSE_LEFT_WRIST,
    POSE_NOSE,
    POSE_RIGHT_SHOULDER,
    POSE_RIGHT_WRIST,
    PRE_ROLL_SEC,
    SETTLE_SEC,
    FrameLandmarks,
)


def _shoulder_width_of(frame: FrameLandmarks, pose_conf_thresh: float) -> float | None:
    l_sh = frame.pose_xyc[POSE_LEFT_SHOULDER]
    r_sh = frame.pose_xyc[POSE_RIGHT_SHOULDER]
    if float(l_sh[2]) >= pose_conf_thresh and float(r_sh[2]) >= pose_conf_thresh:
        w = float(np.linalg.norm(l_sh[:2] - r_sh[:2]))
        if np.isfinite(w) and w >= 1e-3:
            return w
    return None


def _effector_points(
    frame: FrameLandmarks, pose_conf_thresh: float
) -> tuple[tuple[np.ndarray | None, float], ...]:
    if frame.right_hand_present:
        r_pt: np.ndarray | None = frame.right_hand_xyc[0, :2]
    elif float(frame.pose_xyc[POSE_RIGHT_WRIST, 2]) >= pose_conf_thresh:
        r_pt = frame.pose_xyc[POSE_RIGHT_WRIST, :2]
    else:
        r_pt = None

    if frame.left_hand_present:
        l_pt: np.ndarray | None = frame.left_hand_xyc[0, :2]
    elif float(frame.pose_xyc[POSE_LEFT_WRIST, 2]) >= pose_conf_thresh:
        l_pt = frame.pose_xyc[POSE_LEFT_WRIST, :2]
    else:
        l_pt = None

    n_pt: np.ndarray | None = (
        frame.pose_xyc[POSE_NOSE, :2]
        if float(frame.pose_xyc[POSE_NOSE, 2]) >= pose_conf_thresh
        else None
    )
    return ((r_pt, 1.0), (l_pt, 1.0), (n_pt, 0.5))


def compute_pair_motion_energy(
    prev_frame: FrameLandmarks,
    curr_frame: FrameLandmarks,
    pose_conf_thresh: float = 0.15,
) -> float:
    """Ardışık iki kare arasındaki omuz-genişliği/sn biriminde maksimum hareket enerjisi."""
    dt = max(float(curr_frame.timestamp_sec) - float(prev_frame.timestamp_sec), 1e-3)
    scale = _shoulder_width_of(curr_frame, pose_conf_thresh)
    if scale is None:
        scale = _shoulder_width_of(prev_frame, pose_conf_thresh)
    if scale is None:
        scale = 0.25
    scale = max(scale, 1e-3)

    prev_effs = _effector_points(prev_frame, pose_conf_thresh)
    curr_effs = _effector_points(curr_frame, pose_conf_thresh)

    best = 0.0
    for (p_pt, weight), (c_pt, _) in zip(prev_effs, curr_effs):
        if p_pt is not None and c_pt is not None:
            disp = float(np.linalg.norm(c_pt - p_pt))
            speed = weight * (disp / scale) / dt
            if speed > best:
                best = speed
    return float(best)


@dataclass
class SegmentEvent:
    """MotionEndpointSegmenter her kare çıktısı."""

    state: str
    energy: float
    raw_energy: float
    active_duration_sec: float
    completed_sequence: RawSequence | None = None
    completion_reason: str | None = None


class MotionEndpointSegmenter:
    """Mod B: Hareket başlangıcını ve bitişini algılayarak tam işaret dizisi üretir."""

    def __init__(
        self,
        start_energy: float = 0.55,
        end_energy: float = 0.25,
        start_consecutive: int = 2,
        min_duration_sec: float = MIN_GESTURE_SEC,
        max_duration_sec: float = MAX_GESTURE_SEC,
        pre_roll_sec: float = PRE_ROLL_SEC,
        settle_sec: float = SETTLE_SEC,
        cooldown_sec: float = 0.25,
        ema_alpha: float = 0.45,
        min_frames: int = 6,
        pose_conf_thresh: float = 0.15,
        adaptive_low_fps: bool = True,
        require_hand_to_start: bool = True,
        hand_lost_sec: float = 0.25,
    ) -> None:
        self.start_energy = float(start_energy)
        self.end_energy = float(end_energy)
        self.start_consecutive = max(1, int(start_consecutive))
        self.min_duration_sec = float(min_duration_sec)
        self.max_duration_sec = float(max_duration_sec)
        self.pre_roll_sec = float(pre_roll_sec)
        self.settle_sec = float(settle_sec)
        self.cooldown_sec = float(cooldown_sec)
        self.ema_alpha = float(ema_alpha)
        self.min_frames = max(2, int(min_frames))
        self.pose_conf_thresh = float(pose_conf_thresh)
        self.adaptive_low_fps = bool(adaptive_low_fps)
        self.require_hand_to_start = bool(require_hand_to_start)
        self.hand_lost_sec = float(hand_lost_sec)

        self.reset()

    def reset(self) -> None:
        self.state: str = "IDLE"
        self._prev_frame: FrameLandmarks | None = None
        self._ema_energy: float = 0.0
        self._ema_dt: float | None = None
        self._start_streak: int = 0
        self._pre_roll: collections.deque[FrameLandmarks] = collections.deque()
        self._active_frames: list[FrameLandmarks] = []
        self._active_start_ts: float = 0.0
        self._active_motion_frames: int = 0
        self._quiet_since_ts: float | None = None
        self._no_hand_since_ts: float | None = None
        self._cooldown_until_ts: float = 0.0

    def _effective_low_fps_params(self) -> tuple[float, int, int, int, float]:
        """Düşük FPS (<= ~9 FPS) durumunda kırpılmayı önleyen uyarlanabilir eşikler."""
        is_low_fps = (
            self.adaptive_low_fps
            and self._ema_dt is not None
            and self._ema_dt >= 0.11
        )
        if not is_low_fps:
            return (
                self.pre_roll_sec,
                1,
                self.start_consecutive,
                self.min_frames,
                self.ema_alpha,
            )
        eff_pre_roll = max(self.pre_roll_sec, 0.35)
        eff_min_keep = 2
        eff_start_consec = 1 if self.start_consecutive <= 2 else self.start_consecutive
        eff_min_frames = min(self.min_frames, 4)
        eff_ema_alpha = max(self.ema_alpha, 0.55)
        return eff_pre_roll, eff_min_keep, eff_start_consec, eff_min_frames, eff_ema_alpha

    def _trim_pre_roll(self, now_ts: float) -> None:
        eff_pre_roll, eff_min_keep, _, _, _ = self._effective_low_fps_params()
        while (
            len(self._pre_roll) > eff_min_keep
            and (now_ts - float(self._pre_roll[0].timestamp_sec)) > eff_pre_roll
        ):
            self._pre_roll.popleft()

    def update(self, frame: FrameLandmarks) -> SegmentEvent:
        """Yeni kareyi işler ve durum/tamamlanan hareket olayını döndürür."""
        now_ts = float(frame.timestamp_sec)
        if self._prev_frame is not None:
            dt_raw = float(now_ts - float(self._prev_frame.timestamp_sec))
            dt_clamped = max(0.01, min(0.5, dt_raw))
            if self._ema_dt is None:
                self._ema_dt = dt_clamped
            else:
                self._ema_dt = 0.3 * dt_clamped + 0.7 * self._ema_dt
        has_hand = bool(frame.right_hand_present or frame.left_hand_present)
        if self.state == "IDLE" and self.require_hand_to_start and not has_hand:
            raw_e = 0.0
        else:
            raw_e = (
                compute_pair_motion_energy(
                    self._prev_frame, frame, pose_conf_thresh=self.pose_conf_thresh
                )
                if self._prev_frame is not None
                else 0.0
            )
        _, _, eff_start_consec, eff_min_frames, eff_ema_alpha = (
            self._effective_low_fps_params()
        )
        if self._prev_frame is None:
            self._ema_energy = raw_e
        else:
            self._ema_energy = (
                eff_ema_alpha * raw_e + (1.0 - eff_ema_alpha) * self._ema_energy
            )
        self._prev_frame = frame

        if self.state == "COOLDOWN":
            if now_ts < self._cooldown_until_ts:
                return SegmentEvent(
                    state="COOLDOWN",
                    energy=self._ema_energy,
                    raw_energy=raw_e,
                    active_duration_sec=0.0,
                )
            self.state = "IDLE"
            self._start_streak = 0
            self._pre_roll.clear()

        if self.state == "IDLE":
            self._pre_roll.append(frame)
            self._trim_pre_roll(now_ts)

            if self.require_hand_to_start and not has_hand:
                self._start_streak = 0
            elif self._ema_energy >= self.start_energy:
                self._start_streak += 1
            else:
                self._start_streak = 0

            if self._start_streak >= eff_start_consec:
                self.state = "ACTIVE"
                self._active_frames = list(self._pre_roll)
                self._active_start_ts = now_ts
                self._active_motion_frames = 1
                self._quiet_since_ts = None
                self._no_hand_since_ts = None
                self._start_streak = 0
                return SegmentEvent(
                    state="ACTIVE",
                    energy=self._ema_energy,
                    raw_energy=raw_e,
                    active_duration_sec=0.0,
                )

            return SegmentEvent(
                state="IDLE",
                energy=self._ema_energy,
                raw_energy=raw_e,
                active_duration_sec=0.0,
            )

        # self.state == "ACTIVE"
        self._active_frames.append(frame)
        if raw_e >= self.end_energy:
            self._active_motion_frames += 1
        active_dur = max(0.0, now_ts - self._active_start_ts)

        if self._ema_energy <= self.end_energy:
            if self._quiet_since_ts is None:
                self._quiet_since_ts = now_ts
        else:
            self._quiet_since_ts = None

        if has_hand:
            self._no_hand_since_ts = None
        elif self._no_hand_since_ts is None:
            self._no_hand_since_ts = now_ts

        quiet_dur = (
            max(0.0, now_ts - self._quiet_since_ts)
            if self._quiet_since_ts is not None
            else 0.0
        )
        no_hand_dur = (
            max(0.0, now_ts - self._no_hand_since_ts)
            if self._no_hand_since_ts is not None
            else 0.0
        )

        reason: str | None = None
        if quiet_dur >= self.settle_sec:
            reason = "settled"
        elif (
            self.hand_lost_sec > 0.0
            and no_hand_dur >= self.hand_lost_sec
            and active_dur >= self.min_duration_sec
        ):
            reason = "hand_lost"
        elif active_dur >= self.max_duration_sec:
            reason = "max_duration"

        if reason is None:
            return SegmentEvent(
                state="ACTIVE",
                energy=self._ema_energy,
                raw_energy=raw_e,
                active_duration_sec=active_dur,
            )

        # Hareket sonlandı — kısa seğirme kontrolü
        frames_copy = list(self._active_frames)
        if reason == "hand_lost":
            # El indikten sonraki boş kuyruk karelerini kırp (en az eff_min_frames kalsın)
            while (
                len(frames_copy) > eff_min_frames
                and not (
                    frames_copy[-1].right_hand_present
                    or frames_copy[-1].left_hand_present
                )
            ):
                frames_copy.pop()
        self._active_frames.clear()
        self._quiet_since_ts = None
        self._no_hand_since_ts = None
        self._pre_roll.clear()

        seq_dur = (
            max(0.0, float(frames_copy[-1].timestamp_sec) - float(frames_copy[0].timestamp_sec))
            if len(frames_copy) >= 2
            else 0.0
        )
        hand_frames = sum(
            1 for f in frames_copy if f.right_hand_present or f.left_hand_present
        )
        min_req_hand_frames = max(3, eff_min_frames - 1) if self.require_hand_to_start else 0

        is_valid_motion = (
            active_dur >= self.min_duration_sec
            and seq_dur >= self.min_duration_sec
            and len(frames_copy) >= eff_min_frames
            and hand_frames >= min_req_hand_frames
            and self._active_motion_frames >= 2
        )
        self._active_motion_frames = 0
        if is_valid_motion:
            seq = frames_to_raw_sequence(
                frames_copy,
                meta={"capture_mode": "auto", "completion_reason": reason},
            )
            self.state = "COOLDOWN"
            self._cooldown_until_ts = now_ts + self.cooldown_sec
            return SegmentEvent(
                state="COOLDOWN",
                energy=self._ema_energy,
                raw_energy=raw_e,
                active_duration_sec=active_dur,
                completed_sequence=seq,
                completion_reason=reason,
            )

        # Çok kısa seğirme -> sessizce IDLE'a dön
        self.state = "IDLE"
        self._pre_roll.append(frame)
        return SegmentEvent(
            state="IDLE",
            energy=self._ema_energy,
            raw_energy=raw_e,
            active_duration_sec=0.0,
        )


class SlidingWindowBuffer:
    """Mod A: Sürekli kayan zaman penceresi tamponu (Faz 6 canlı çıkarım için hazır)."""

    def __init__(
        self,
        window_sec: float = DEFAULT_SLIDING_WINDOW_SEC,
        min_window_sec: float = 0.50,
        min_frames: int = 8,
        stride_frames: int = 3,
        ema_alpha: float = 0.45,
        pose_conf_thresh: float = 0.15,
    ) -> None:
        self.window_sec = float(window_sec)
        self.min_window_sec = float(min_window_sec)
        self.min_frames = max(2, int(min_frames))
        self.stride_frames = max(1, int(stride_frames))
        self.ema_alpha = float(ema_alpha)
        self.pose_conf_thresh = float(pose_conf_thresh)
        self.reset()

    def reset(self) -> None:
        self._frames: collections.deque[FrameLandmarks] = collections.deque()
        self._prev_frame: FrameLandmarks | None = None
        self._ema_energy: float = 0.0
        self._frames_since_emit: int = 0

    def update(self, frame: FrameLandmarks) -> tuple[bool, RawSequence | None, float]:
        """Kareyi pencereye ekler; stride dolunca (True, RawSequence, energy) döndürür."""
        now_ts = float(frame.timestamp_sec)
        raw_e = (
            compute_pair_motion_energy(
                self._prev_frame, frame, pose_conf_thresh=self.pose_conf_thresh
            )
            if self._prev_frame is not None
            else 0.0
        )
        if self._prev_frame is None:
            self._ema_energy = raw_e
        else:
            self._ema_energy = (
                self.ema_alpha * raw_e + (1.0 - self.ema_alpha) * self._ema_energy
            )
        self._prev_frame = frame

        self._frames.append(frame)
        while (
            len(self._frames) > self.min_frames
            and (now_ts - float(self._frames[0].timestamp_sec)) > self.window_sec
        ):
            self._frames.popleft()

        self._frames_since_emit += 1
        span = (
            float(self._frames[-1].timestamp_sec) - float(self._frames[0].timestamp_sec)
            if len(self._frames) >= 2
            else 0.0
        )
        ready = (
            len(self._frames) >= self.min_frames
            and span >= self.min_window_sec
            and self._frames_since_emit >= self.stride_frames
        )
        if not ready:
            return False, None, self._ema_energy

        self._frames_since_emit = 0
        seq = frames_to_raw_sequence(
            list(self._frames), meta={"capture_mode": "sliding"}
        )
        return True, seq, self._ema_energy
