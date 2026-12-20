"""İskelet çıkarım arka uçları (PC MediaPipe ve ileride T3 Gemstone O1 NPU)."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from tid_v2.core.hand_tracker import TwoHandTracker
from tid_v2.core.schema import (
    MP_POSE_INDICES,
    NUM_HAND_LANDMARKS,
    NUM_POSE_LANDMARKS,
    FrameLandmarks,
    HandCandidate,
)


class LandmarkBackend(ABC):
    """Tüm iskelet çıkarım arka uçları için ortak arayüz."""

    @abstractmethod
    def process(
        self, bgr_frame: np.ndarray, timestamp_sec: float | None = None
    ) -> FrameLandmarks:
        """BGR kareyi işler ve standart 53-eklemli FrameLandmarks döndürür."""

    @abstractmethod
    def reset(self) -> None:
        """Takip ve zamansal iç durumu sıfırlar."""

    @abstractmethod
    def close(self) -> None:
        """Model ve donanım kaynaklarını serbest bırakır."""

    def __enter__(self) -> LandmarkBackend:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def _canonicalize_mp_handedness(raw_label: str, input_is_mirrored: bool) -> str | None:
    """MediaPipe selfie/aynalı el etiketini anatomik etikete çevirir."""
    if raw_label not in ("Left", "Right"):
        return None
    if input_is_mirrored:
        return raw_label
    return "Right" if raw_label == "Left" else "Left"


class MediaPipeBackend(LandmarkBackend):
    """PC için MediaPipe Pose + Hands tabanlı 53-eklem çıkarıcı."""

    def __init__(
        self,
        pose_complexity: int = 1,
        hand_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        pose_vis_threshold: float = 0.15,
        input_is_mirrored: bool = False,
        tracker: TwoHandTracker | None = None,
        process_size: tuple[int, int] | None = None,
        pose_interval: int = 1,
        parallel: bool = False,
    ) -> None:
        import cv2
        import mediapipe as mp

        self._cv2 = cv2
        self.pose_vis_threshold = float(pose_vis_threshold)
        self.input_is_mirrored = bool(input_is_mirrored)
        self.tracker = tracker if tracker is not None else TwoHandTracker()
        self.process_size = process_size
        self.pose_interval = max(1, int(pose_interval))
        self.parallel = bool(parallel)
        self._pool = ThreadPoolExecutor(max_workers=2) if self.parallel else None
        self._frame_idx = 0
        self._last_pose_results: Any = None

        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=int(pose_complexity),
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=float(min_detection_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=int(hand_complexity),
            min_detection_confidence=float(min_detection_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )

    def reset(self) -> None:
        self.tracker.reset()
        self._frame_idx = 0
        self._last_pose_results = None

    def process(
        self, bgr_frame: np.ndarray, timestamp_sec: float | None = None
    ) -> FrameLandmarks:
        ts = time.perf_counter() if timestamp_sec is None else float(timestamp_sec)
        work = bgr_frame
        if self.process_size is not None:
            pw, ph = int(self.process_size[0]), int(self.process_size[1])
            if work.shape[1] != pw or work.shape[0] != ph:
                work = self._cv2.resize(
                    work, (pw, ph), interpolation=self._cv2.INTER_LINEAR
                )

        rgb_frame = self._cv2.cvtColor(work, self._cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        run_pose = (
            self._last_pose_results is None
            or (self._frame_idx % self.pose_interval == 0)
        )
        if self._pool is not None and run_pose:
            fut_pose = self._pool.submit(self._pose.process, rgb_frame)
            fut_hands = self._pool.submit(self._hands.process, rgb_frame)
            self._last_pose_results = fut_pose.result()
            hands_results = fut_hands.result()
        else:
            if run_pose:
                self._last_pose_results = self._pose.process(rgb_frame)
            hands_results = self._hands.process(rgb_frame)

        pose_results = self._last_pose_results
        self._frame_idx += 1
        rgb_frame.flags.writeable = True

        pose_xyc = np.zeros((NUM_POSE_LANDMARKS, 3), dtype=np.float32)
        if pose_results is not None and getattr(pose_results, "pose_landmarks", None):
            pose_lms = pose_results.pose_landmarks.landmark
            for slot, mp_idx in enumerate(MP_POSE_INDICES):
                lm = pose_lms[mp_idx]
                vis = float(getattr(lm, "visibility", 1.0))
                if vis >= self.pose_vis_threshold:
                    pose_xyc[slot, 0] = float(lm.x)
                    pose_xyc[slot, 1] = float(lm.y)
                    pose_xyc[slot, 2] = vis

        candidates: list[HandCandidate] = []
        if (
            hands_results is not None
            and getattr(hands_results, "multi_hand_landmarks", None)
        ):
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
                    hint = _canonicalize_mp_handedness(
                        cls_info.label, self.input_is_mirrored
                    )
                    h_score = float(getattr(cls_info, "score", 1.0))

                candidates.append(
                    HandCandidate(
                        xyc=xyc,
                        handedness_hint=hint,
                        handedness_score=h_score,
                        det_score=max(0.5, h_score),
                    )
                )

        return self.tracker.assign(candidates, pose_xyc, ts)

    def close(self) -> None:
        if getattr(self, "_pool", None) is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        if getattr(self, "_pose", None) is not None:
            self._pose.close()
            self._pose = None
        if getattr(self, "_hands", None) is not None:
            self._hands.close()
            self._hands = None
