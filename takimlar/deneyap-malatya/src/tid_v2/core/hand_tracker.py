"""Pose-bilek ve zamansal süreklilik destekli çift el eşleştirici."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tid_v2.core.schema import (
    NUM_HAND_LANDMARKS,
    POSE_LEFT_SHOULDER,
    POSE_LEFT_WRIST,
    POSE_RIGHT_SHOULDER,
    POSE_RIGHT_WRIST,
    FrameLandmarks,
    HandCandidate,
)

_SLOTS: tuple[str, str] = ("Right", "Left")
_SLOT_WRIST_IDX: dict[str, int] = {
    "Right": POSE_RIGHT_WRIST,
    "Left": POSE_LEFT_WRIST,
}


@dataclass
class _SlotMemory:
    prev_wrist: np.ndarray | None = None
    prev_vel: np.ndarray | None = None
    prev_ts: float | None = None


class TwoHandTracker:
    """Algılanan el adaylarını anatomik Sağ/Sol el slotlarına kararlı biçimde kilitler.

    Çaprazlama, hızlı hareket ve kısa örtüşmelerde MediaPipe veya diğer el
    modellerinin sağ/sol tahminleri dalgalansa bile gövde bilekleri ve
    zamansal süreklilik ile slot kararlılığını korur.
    """

    def __init__(
        self,
        pose_conf_thresh: float = 0.25,
        max_memory_sec: float = 0.50,
        dedup_wrist_dist: float = 0.18,
        w_pose: float = 1.0,
        w_temporal: float = 0.65,
        w_hint: float = 0.45,
        w_side_prior: float = 0.05,
    ) -> None:
        self.pose_conf_thresh = float(pose_conf_thresh)
        self.max_memory_sec = float(max_memory_sec)
        self.dedup_wrist_dist = float(dedup_wrist_dist)
        self.w_pose = float(w_pose)
        self.w_temporal = float(w_temporal)
        self.w_hint = float(w_hint)
        self.w_side_prior = float(w_side_prior)
        self._memory: dict[str, _SlotMemory] = {
            "Right": _SlotMemory(),
            "Left": _SlotMemory(),
        }

    def reset(self) -> None:
        """Tüm zamansal el hafızasını sıfırlar."""
        for slot in _SLOTS:
            self._memory[slot] = _SlotMemory()

    def _compute_ref_scale(self, pose_xyc: np.ndarray) -> float:
        l_sh = pose_xyc[POSE_LEFT_SHOULDER]
        r_sh = pose_xyc[POSE_RIGHT_SHOULDER]
        if l_sh[2] >= self.pose_conf_thresh and r_sh[2] >= self.pose_conf_thresh:
            dist = float(np.linalg.norm(l_sh[:2] - r_sh[:2]))
            return max(dist, 0.08)
        return 0.25

    def _deduplicate_candidates(
        self, candidates: list[HandCandidate], ref_scale: float
    ) -> list[HandCandidate]:
        ordered = sorted(candidates, key=lambda c: c.det_score, reverse=True)
        min_dist = self.dedup_wrist_dist * ref_scale
        kept: list[HandCandidate] = []
        for cand in ordered:
            wrist = cand.xyc[0, :2]
            is_dup = any(
                float(np.linalg.norm(wrist - prev.xyc[0, :2])) < min_dist
                for prev in kept
            )
            if not is_dup:
                kept.append(cand)
            if len(kept) == 2:
                break
        return kept

    def _pair_cost(
        self,
        cand: HandCandidate,
        slot: str,
        pose_xyc: np.ndarray,
        ref_scale: float,
        timestamp_sec: float,
    ) -> tuple[float, str]:
        wrist = cand.xyc[0, :2]
        cost = 0.0
        used_pose = False
        used_temporal = False

        # 1. Pose bilek mesafesi (pose bileği yoksa yeni/belirsiz bilek taban maliyeti)
        pose_wrist = pose_xyc[_SLOT_WRIST_IDX[slot]]
        if pose_wrist[2] >= self.pose_conf_thresh:
            dist_pose = float(np.linalg.norm(wrist - pose_wrist[:2])) / ref_scale
            cost += self.w_pose * dist_pose
            used_pose = True
        else:
            cost += self.w_pose * 0.35

        # 2. Zamansal süreklilik (sönümlü hız tahmini; hafıza yoksa taban maliyeti)
        mem = self._memory[slot]
        if mem.prev_wrist is not None and mem.prev_ts is not None:
            dt = timestamp_sec - mem.prev_ts
            if 0.0 < dt <= self.max_memory_sec:
                if mem.prev_vel is not None:
                    w_pred = mem.prev_wrist + 0.5 * mem.prev_vel * min(dt, 0.1)
                else:
                    w_pred = mem.prev_wrist
                dist_temp = float(np.linalg.norm(wrist - w_pred)) / ref_scale
                cost += self.w_temporal * math.exp(-dt / 0.25) * dist_temp
                used_temporal = True
            else:
                cost += self.w_temporal * 0.35
        else:
            cost += self.w_temporal * 0.35

        # 3. Kanonik handedness ipucu
        if cand.handedness_hint is not None and cand.handedness_hint != slot:
            cost += self.w_hint * max(0.0, float(cand.handedness_score))

        # 4. Zayıf anatomik yan önceliği (yalnızca pose bileği ve zamansal hafıza yoksa)
        if not used_pose and not used_temporal:
            l_sh = pose_xyc[POSE_LEFT_SHOULDER]
            r_sh = pose_xyc[POSE_RIGHT_SHOULDER]
            if l_sh[2] >= self.pose_conf_thresh and r_sh[2] >= self.pose_conf_thresh:
                cx = 0.5 * float(l_sh[0] + r_sh[0])
                if (slot == "Right" and float(wrist[0]) >= cx) or (
                    slot == "Left" and float(wrist[0]) <= cx
                ):
                    cost += self.w_side_prior

        if used_pose and used_temporal:
            source = "pose+temporal"
        elif used_pose:
            source = "pose"
        elif used_temporal:
            source = "temporal"
        else:
            source = "handedness"

        return cost, source

    def _update_slot_memory(
        self, slot: str, wrist: np.ndarray, timestamp_sec: float
    ) -> None:
        mem = self._memory[slot]
        if mem.prev_wrist is not None and mem.prev_ts is not None:
            dt = timestamp_sec - mem.prev_ts
            if 1e-4 < dt <= self.max_memory_sec:
                inst_vel = (wrist - mem.prev_wrist) / np.float32(dt)
                if mem.prev_vel is None:
                    mem.prev_vel = inst_vel.astype(np.float32)
                else:
                    mem.prev_vel = (
                        0.6 * mem.prev_vel + 0.4 * inst_vel
                    ).astype(np.float32)
            else:
                mem.prev_vel = None
        else:
            mem.prev_vel = None

        mem.prev_wrist = wrist.astype(np.float32).copy()
        mem.prev_ts = float(timestamp_sec)

    def assign(
        self,
        candidates: list[HandCandidate],
        pose_xyc: np.ndarray,
        timestamp_sec: float,
    ) -> FrameLandmarks:
        """El adaylarını Right/Left slotlarına atar ve FrameLandmarks döndürür."""
        pose_arr = np.asarray(pose_xyc, dtype=np.float32)
        ref_scale = self._compute_ref_scale(pose_arr)
        kept = self._deduplicate_candidates(candidates, ref_scale)

        empty_hand = lambda: np.zeros((NUM_HAND_LANDMARKS, 3), dtype=np.float32)
        right_xyc, left_xyc = empty_hand(), empty_hand()
        right_present, left_present = False, False
        right_source, left_source = "none", "none"

        if len(kept) == 1:
            cand = kept[0]
            c_r, s_r = self._pair_cost(cand, "Right", pose_arr, ref_scale, timestamp_sec)
            c_l, s_l = self._pair_cost(cand, "Left", pose_arr, ref_scale, timestamp_sec)
            if c_r <= c_l:
                right_xyc, right_present, right_source = cand.xyc.copy(), True, s_r
            else:
                left_xyc, left_present, left_source = cand.xyc.copy(), True, s_l
        elif len(kept) == 2:
            c0_r, s0_r = self._pair_cost(kept[0], "Right", pose_arr, ref_scale, timestamp_sec)
            c0_l, s0_l = self._pair_cost(kept[0], "Left", pose_arr, ref_scale, timestamp_sec)
            c1_r, s1_r = self._pair_cost(kept[1], "Right", pose_arr, ref_scale, timestamp_sec)
            c1_l, s1_l = self._pair_cost(kept[1], "Left", pose_arr, ref_scale, timestamp_sec)

            if (c0_r + c1_l) <= (c0_l + c1_r):
                right_xyc, right_present, right_source = kept[0].xyc.copy(), True, s0_r
                left_xyc, left_present, left_source = kept[1].xyc.copy(), True, s1_l
            else:
                right_xyc, right_present, right_source = kept[1].xyc.copy(), True, s1_r
                left_xyc, left_present, left_source = kept[0].xyc.copy(), True, s0_l

        if right_present:
            self._update_slot_memory("Right", right_xyc[0, :2], timestamp_sec)
        if left_present:
            self._update_slot_memory("Left", left_xyc[0, :2], timestamp_sec)

        return FrameLandmarks(
            timestamp_sec=float(timestamp_sec),
            pose_xyc=pose_arr.copy(),
            right_hand_xyc=right_xyc,
            left_hand_xyc=left_xyc,
            right_hand_present=right_present,
            left_hand_present=left_present,
            right_hand_source=right_source,
            left_hand_source=left_source,
        )
