"""TİD v2 ham zaman-damgalı dizi I/O, boşluk onarımı ve 244-özellik çıkarıcı.

Bu modül hem PC eğitiminde hem de T3 Gemstone O1 çıkarımında birebir aynı
özellik temsili ve zaman-tabanlı yeniden örneklemeyi garanti eder.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from tid_v2.core.schema import (
    FEATURE_DIM,
    GLOBAL_XY_DIM,
    HAND_KEYPOINT_INDICES,
    HEAD_SLOTS,
    LOCAL_HAND_DIM,
    NUM_HAND_LANDMARKS,
    NUM_POSE_LANDMARKS,
    NUM_TOTAL_LANDMARKS,
    POSE_LEFT_EAR,
    POSE_LEFT_EYE,
    POSE_LEFT_SHOULDER,
    POSE_LEFT_WRIST,
    POSE_NOSE,
    POSE_RIGHT_EAR,
    POSE_RIGHT_EYE,
    POSE_RIGHT_SHOULDER,
    POSE_RIGHT_WRIST,
    RELATIONAL_DIM,
    SCHEMA_VERSION,
    TARGET_SEQ_LEN,
    VELOCITY_DIM,
    FrameLandmarks,
)

_KEYPOINT_IDX_ARR = np.asarray(HAND_KEYPOINT_INDICES, dtype=np.int32)


@dataclass
class RawSequence:
    """Ham zaman-damgalı 53-eklem kaydı."""

    timestamps: np.ndarray  # (N,) float64 (saniye)
    pose_xyc: np.ndarray  # (N, 11, 3) float32
    right_hand_xyc: np.ndarray  # (N, 21, 3) float32
    left_hand_xyc: np.ndarray  # (N, 21, 3) float32
    right_hand_present: np.ndarray  # (N,) bool
    left_hand_present: np.ndarray  # (N,) bool
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64).reshape(-1)
        n = len(self.timestamps)
        if n < 1:
            raise ValueError("RawSequence en az 1 kare içermelidir.")

        self.pose_xyc = np.asarray(self.pose_xyc, dtype=np.float32)
        self.right_hand_xyc = np.asarray(self.right_hand_xyc, dtype=np.float32)
        self.left_hand_xyc = np.asarray(self.left_hand_xyc, dtype=np.float32)
        self.right_hand_present = np.asarray(self.right_hand_present, dtype=bool).reshape(-1)
        self.left_hand_present = np.asarray(self.left_hand_present, dtype=bool).reshape(-1)

        if self.pose_xyc.shape != (n, NUM_POSE_LANDMARKS, 3):
            raise ValueError(f"pose_xyc şekli ({n}, {NUM_POSE_LANDMARKS}, 3) olmalı.")
        if self.right_hand_xyc.shape != (n, NUM_HAND_LANDMARKS, 3):
            raise ValueError(f"right_hand_xyc şekli ({n}, {NUM_HAND_LANDMARKS}, 3) olmalı.")
        if self.left_hand_xyc.shape != (n, NUM_HAND_LANDMARKS, 3):
            raise ValueError(f"left_hand_xyc şekli ({n}, {NUM_HAND_LANDMARKS}, 3) olmalı.")
        if len(self.right_hand_present) != n or len(self.left_hand_present) != n:
            raise ValueError("El varlık maskelerinin uzunluğu kare sayısıyla eşleşmelidir.")

    @property
    def num_frames(self) -> int:
        return int(len(self.timestamps))

    @property
    def duration_sec(self) -> float:
        if len(self.timestamps) < 2:
            return 0.0
        return float(max(0.0, self.timestamps[-1] - self.timestamps[0]))

    def copy(self) -> RawSequence:
        return RawSequence(
            timestamps=self.timestamps.copy(),
            pose_xyc=self.pose_xyc.copy(),
            right_hand_xyc=self.right_hand_xyc.copy(),
            left_hand_xyc=self.left_hand_xyc.copy(),
            right_hand_present=self.right_hand_present.copy(),
            left_hand_present=self.left_hand_present.copy(),
            meta=dict(self.meta),
        )

    def slice_frames(self, start_idx: int, end_idx: int) -> RawSequence:
        """[start_idx, end_idx) aralığından yeni bir RawSequence döndürür."""
        return RawSequence(
            timestamps=self.timestamps[start_idx:end_idx].copy(),
            pose_xyc=self.pose_xyc[start_idx:end_idx].copy(),
            right_hand_xyc=self.right_hand_xyc[start_idx:end_idx].copy(),
            left_hand_xyc=self.left_hand_xyc[start_idx:end_idx].copy(),
            right_hand_present=self.right_hand_present[start_idx:end_idx].copy(),
            left_hand_present=self.left_hand_present[start_idx:end_idx].copy(),
            meta=dict(self.meta),
        )


def frames_to_raw_sequence(
    frames: Sequence[FrameLandmarks], meta: dict[str, Any] | None = None
) -> RawSequence:
    """FrameLandmarks listesini zaman-damgalı RawSequence nesnesine dönüştürür."""
    if not frames:
        raise ValueError("frames_to_raw_sequence için en az 1 kare gereklidir.")

    t0 = float(frames[0].timestamp_sec)
    timestamps = np.asarray([float(f.timestamp_sec) - t0 for f in frames], dtype=np.float64)
    pose_xyc = np.stack([f.pose_xyc for f in frames], axis=0).astype(np.float32)
    right_hand_xyc = np.stack([f.right_hand_xyc for f in frames], axis=0).astype(np.float32)
    left_hand_xyc = np.stack([f.left_hand_xyc for f in frames], axis=0).astype(np.float32)
    right_present = np.asarray([bool(f.right_hand_present) for f in frames], dtype=bool)
    left_present = np.asarray([bool(f.left_hand_present) for f in frames], dtype=bool)

    return RawSequence(
        timestamps=timestamps,
        pose_xyc=pose_xyc,
        right_hand_xyc=right_hand_xyc,
        left_hand_xyc=left_hand_xyc,
        right_hand_present=right_present,
        left_hand_present=left_present,
        meta=dict(meta) if meta else {},
    )


def save_raw_npz(path: Path | str, raw: RawSequence) -> None:
    """Ham diziyi sıkıştırılmış .npz dosyası olarak kaydeder."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps(raw.meta, ensure_ascii=False)
    np.savez_compressed(
        out_path,
        schema_version=np.asarray(SCHEMA_VERSION),
        timestamps=raw.timestamps.astype(np.float64),
        pose_xyc=raw.pose_xyc.astype(np.float32),
        right_hand_xyc=raw.right_hand_xyc.astype(np.float32),
        left_hand_xyc=raw.left_hand_xyc.astype(np.float32),
        right_hand_present=raw.right_hand_present.astype(bool),
        left_hand_present=raw.left_hand_present.astype(bool),
        meta_json=np.asarray(meta_json),
    )


def load_raw_npz(path: Path | str) -> RawSequence:
    """Sıkıştırılmış .npz dosyasından RawSequence yükler."""
    with np.load(Path(path), allow_pickle=False) as data:
        meta_raw = data["meta_json"].item() if "meta_json" in data else "{}"
        meta = json.loads(str(meta_raw)) if meta_raw else {}
        return RawSequence(
            timestamps=data["timestamps"],
            pose_xyc=data["pose_xyc"],
            right_hand_xyc=data["right_hand_xyc"],
            left_hand_xyc=data["left_hand_xyc"],
            right_hand_present=data["right_hand_present"],
            left_hand_present=data["left_hand_present"],
            meta=meta,
        )


def _fill_short_gaps_channel(
    values: np.ndarray, present: np.ndarray, max_gap_frames: int
) -> tuple[np.ndarray, np.ndarray]:
    """İki geçerli kare arasındaki 1..max_gap_frames boşluğu doğrusal doldurur."""
    n = len(present)
    out_vals = values.copy()
    out_pres = present.copy()
    if max_gap_frames <= 0 or n < 3:
        return out_vals, out_pres

    valid_indices = np.flatnonzero(present)
    if len(valid_indices) < 2:
        return out_vals, out_pres

    for k in range(len(valid_indices) - 1):
        i0 = int(valid_indices[k])
        i1 = int(valid_indices[k + 1])
        gap = i1 - i0 - 1
        if 1 <= gap <= max_gap_frames:
            v0 = values[i0]
            v1 = values[i1]
            for step in range(1, gap + 1):
                alpha = np.float32(step / float(gap + 1))
                out_vals[i0 + step] = (np.float32(1.0) - alpha) * v0 + alpha * v1
                out_pres[i0 + step] = True

    return out_vals, out_pres


def interpolate_short_gaps(
    raw: RawSequence, max_gap_frames: int = 4, pose_conf_thresh: float = 0.15
) -> RawSequence:
    """Kısa el ve pose eklem kayıplarını doğrusal enterpolasyonla onarır."""
    out = raw.copy()
    out.right_hand_xyc, out.right_hand_present = _fill_short_gaps_channel(
        out.right_hand_xyc, out.right_hand_present, max_gap_frames
    )
    out.left_hand_xyc, out.left_hand_present = _fill_short_gaps_channel(
        out.left_hand_xyc, out.left_hand_present, max_gap_frames
    )

    for slot in range(NUM_POSE_LANDMARKS):
        slot_valid = out.pose_xyc[:, slot, 2] >= pose_conf_thresh
        filled_vals, _ = _fill_short_gaps_channel(
            out.pose_xyc[:, slot, :], slot_valid, max_gap_frames
        )
        out.pose_xyc[:, slot, :] = filled_vals

    return out


def _resample_presence_aware(
    values: np.ndarray,
    present: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """İki komşu da geçerliyse harmanlar; yalnızca biri geçerliyse en yakın komşuyu seçer."""
    target_len = len(lo)
    out_vals = np.zeros((target_len,) + values.shape[1:], dtype=np.float32)
    out_pres = np.zeros(target_len, dtype=bool)

    for idx in range(target_len):
        i0 = int(lo[idx])
        i1 = int(hi[idx])
        a = float(alpha[idx])
        p0 = bool(present[i0])
        p1 = bool(present[i1])

        if p0 and p1:
            out_vals[idx] = (1.0 - a) * values[i0] + a * values[i1]
            out_pres[idx] = True
        elif p0 and a < 0.5:
            out_vals[idx] = values[i0]
            out_pres[idx] = True
        elif p1 and a >= 0.5:
            out_vals[idx] = values[i1]
            out_pres[idx] = True

    return out_vals, out_pres


def resample_raw_sequence(
    raw: RawSequence,
    target_len: int = TARGET_SEQ_LEN,
    pose_conf_thresh: float = 0.15,
) -> RawSequence:
    """Zaman-damgalı diziyi gerçek zaman ekseni üzerinden sabit target_len kareye örnekler."""
    if target_len < 1:
        raise ValueError("target_len en az 1 olmalıdır.")

    n = raw.num_frames
    t_src = raw.timestamps
    if n == 1 or t_src[-1] <= t_src[0]:
        t_dst = np.full(target_len, float(t_src[0]), dtype=np.float64)
        return RawSequence(
            timestamps=t_dst,
            pose_xyc=np.repeat(raw.pose_xyc[:1], target_len, axis=0),
            right_hand_xyc=np.repeat(raw.right_hand_xyc[:1], target_len, axis=0),
            left_hand_xyc=np.repeat(raw.left_hand_xyc[:1], target_len, axis=0),
            right_hand_present=np.repeat(raw.right_hand_present[:1], target_len, axis=0),
            left_hand_present=np.repeat(raw.left_hand_present[:1], target_len, axis=0),
            meta=dict(raw.meta),
        )

    t_dst = np.linspace(float(t_src[0]), float(t_src[-1]), target_len, dtype=np.float64)
    lo = np.searchsorted(t_src, t_dst, side="right") - 1
    lo = np.clip(lo, 0, n - 2)
    hi = lo + 1
    denom = np.maximum(t_src[hi] - t_src[lo], 1e-9)
    alpha = np.clip((t_dst - t_src[lo]) / denom, 0.0, 1.0)

    r_vals, r_pres = _resample_presence_aware(
        raw.right_hand_xyc, raw.right_hand_present, lo, hi, alpha
    )
    l_vals, l_pres = _resample_presence_aware(
        raw.left_hand_xyc, raw.left_hand_present, lo, hi, alpha
    )

    pose_out = np.zeros((target_len, NUM_POSE_LANDMARKS, 3), dtype=np.float32)
    for slot in range(NUM_POSE_LANDMARKS):
        slot_pres = raw.pose_xyc[:, slot, 2] >= pose_conf_thresh
        s_vals, s_out_pres = _resample_presence_aware(
            raw.pose_xyc[:, slot, :], slot_pres, lo, hi, alpha
        )
        s_vals[~s_out_pres] = 0.0
        pose_out[:, slot, :] = s_vals

    return RawSequence(
        timestamps=t_dst,
        pose_xyc=pose_out,
        right_hand_xyc=r_vals,
        left_hand_xyc=l_vals,
        right_hand_present=r_pres,
        left_hand_present=l_pres,
        meta=dict(raw.meta),
    )


def _compute_shoulder_references(
    pose_xyc: np.ndarray, pose_conf_thresh: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Her kare için omuz merkezi ve genişliğini hesaplar; geçici boşluklarda en yakın geçerlisini taşır."""
    n = pose_xyc.shape[0]
    centers = np.zeros((n, 2), dtype=np.float32)
    widths = np.zeros(n, dtype=np.float32)
    valid = np.zeros(n, dtype=bool)

    for i in range(n):
        l_sh = pose_xyc[i, POSE_LEFT_SHOULDER]
        r_sh = pose_xyc[i, POSE_RIGHT_SHOULDER]
        if l_sh[2] >= pose_conf_thresh and r_sh[2] >= pose_conf_thresh:
            w = float(np.linalg.norm(l_sh[:2] - r_sh[:2]))
            if np.isfinite(w) and w >= 1e-3:
                centers[i] = (l_sh[:2] + r_sh[:2]) * np.float32(0.5)
                widths[i] = np.float32(w)
                valid[i] = True

    valid_idx = np.flatnonzero(valid)
    if len(valid_idx) == 0:
        return centers, widths, valid, False

    ref_centers = centers.copy()
    ref_widths = widths.copy()
    for i in range(n):
        if not valid[i]:
            nearest = int(valid_idx[np.argmin(np.abs(valid_idx - i))])
            ref_centers[i] = centers[nearest]
            ref_widths[i] = widths[nearest]

    return ref_centers, ref_widths, valid, True


def compute_motion_energy(
    raw: RawSequence, pose_conf_thresh: float = 0.15
) -> np.ndarray:
    """Omuz-genişliği/saniye biriminde (N,) anlık hareket enerjisini hesaplar."""
    n = raw.num_frames
    energy = np.zeros(n, dtype=np.float32)
    if n < 2:
        return energy

    _, ref_widths, _, has_any_sh = _compute_shoulder_references(
        raw.pose_xyc, pose_conf_thresh
    )
    if not has_any_sh:
        ref_widths = np.full(n, 0.25, dtype=np.float32)

    # Efektör konumları ve geçerlilikleri: sağ bilek, sol bilek, burun
    eff_xy = np.zeros((n, 3, 2), dtype=np.float32)
    eff_ok = np.zeros((n, 3), dtype=bool)

    for i in range(n):
        if raw.right_hand_present[i]:
            eff_xy[i, 0] = raw.right_hand_xyc[i, 0, :2]
            eff_ok[i, 0] = True
        elif raw.pose_xyc[i, POSE_RIGHT_WRIST, 2] >= pose_conf_thresh:
            eff_xy[i, 0] = raw.pose_xyc[i, POSE_RIGHT_WRIST, :2]
            eff_ok[i, 0] = True

        if raw.left_hand_present[i]:
            eff_xy[i, 1] = raw.left_hand_xyc[i, 0, :2]
            eff_ok[i, 1] = True
        elif raw.pose_xyc[i, POSE_LEFT_WRIST, 2] >= pose_conf_thresh:
            eff_xy[i, 1] = raw.pose_xyc[i, POSE_LEFT_WRIST, :2]
            eff_ok[i, 1] = True

        if raw.pose_xyc[i, POSE_NOSE, 2] >= pose_conf_thresh:
            eff_xy[i, 2] = raw.pose_xyc[i, POSE_NOSE, :2]
            eff_ok[i, 2] = True

    weights = (1.0, 1.0, 0.5)
    for i in range(1, n):
        dt = max(float(raw.timestamps[i] - raw.timestamps[i - 1]), 1e-3)
        scale = max(float(ref_widths[i]), 1e-3)
        best = 0.0
        for e_idx, weight in enumerate(weights):
            if eff_ok[i, e_idx] and eff_ok[i - 1, e_idx]:
                disp = float(np.linalg.norm(eff_xy[i, e_idx] - eff_xy[i - 1, e_idx]))
                speed = weight * (disp / scale) / dt
                if speed > best:
                    best = speed
        energy[i] = np.float32(best)

    return energy


def extract_sequence_features(
    raw: RawSequence,
    target_len: int = TARGET_SEQ_LEN,
    max_gap_frames: int = 4,
    pose_conf_thresh: float = 0.15,
) -> np.ndarray:
    """Ham diziyi boşluk-onarımlı, zaman-normalizasyonlu (T, 244) float32 tensöre çevirir."""
    repaired = interpolate_short_gaps(
        raw, max_gap_frames=max_gap_frames, pose_conf_thresh=pose_conf_thresh
    )
    seq = resample_raw_sequence(
        repaired, target_len=target_len, pose_conf_thresh=pose_conf_thresh
    )

    t_len = seq.num_frames
    features = np.zeros((t_len, FEATURE_DIM), dtype=np.float32)

    ref_centers, ref_widths, sh_valid, has_any_sh = _compute_shoulder_references(
        seq.pose_xyc, pose_conf_thresh
    )
    if not has_any_sh:
        return features

    # --- 53 noktanın geçerlilik maskesi ve gövde-merkezli küresel konumları ---
    pts_53 = np.concatenate(
        [seq.pose_xyc[:, :, :2], seq.right_hand_xyc[:, :, :2], seq.left_hand_xyc[:, :, :2]],
        axis=1,
    )
    valid_53 = np.zeros((t_len, NUM_TOTAL_LANDMARKS), dtype=bool)
    valid_53[:, :NUM_POSE_LANDMARKS] = seq.pose_xyc[:, :, 2] >= pose_conf_thresh
    valid_53[:, NUM_POSE_LANDMARKS : NUM_POSE_LANDMARKS + NUM_HAND_LANDMARKS] = (
        seq.right_hand_present[:, None]
    )
    valid_53[:, NUM_POSE_LANDMARKS + NUM_HAND_LANDMARKS :] = seq.left_hand_present[:, None]

    global_xy = np.zeros((t_len, NUM_TOTAL_LANDMARKS, 2), dtype=np.float32)
    centered = (pts_53 - ref_centers[:, None, :]) / ref_widths[:, None, None]
    np.clip(centered, -5.0, 5.0, out=centered)
    global_xy[valid_53] = centered[valid_53]

    # Dilim A [0:106]: Gövde-merkezli küresel konum
    features[:, :GLOBAL_XY_DIM] = global_xy.reshape(t_len, GLOBAL_XY_DIM)

    # Dilim B [106:186]: Bilek-merkezli yerel el şekli (2 x 20 x 2)
    local_hands = np.zeros((t_len, 2, NUM_HAND_LANDMARKS - 1, 2), dtype=np.float32)
    for t in range(t_len):
        sw = float(ref_widths[t])
        for h_idx, (present, hand_xyc) in enumerate(
            (
                (seq.right_hand_present[t], seq.right_hand_xyc[t]),
                (seq.left_hand_present[t], seq.left_hand_xyc[t]),
            )
        ):
            if not present:
                continue
            wrist = hand_xyc[0, :2]
            palm_dist = float(np.linalg.norm(hand_xyc[9, :2] - wrist))
            palm_scale = max(palm_dist, 0.02 * sw, 1e-4)
            rel = (hand_xyc[1:, :2] - wrist[None, :]) / np.float32(palm_scale)
            np.clip(rel, -4.0, 4.0, out=rel)
            local_hands[t, h_idx] = rel

    vel_offset = GLOBAL_XY_DIM + LOCAL_HAND_DIM
    features[:, GLOBAL_XY_DIM:vel_offset] = local_hands.reshape(t_len, LOCAL_HAND_DIM)

    # Dilim C [186:232]: Kilit nokta hızları (11 pose + 6 sağ el + 6 sol el = 23 x 2)
    r_kp_idx = NUM_POSE_LANDMARKS + _KEYPOINT_IDX_ARR
    l_kp_idx = NUM_POSE_LANDMARKS + NUM_HAND_LANDMARKS + _KEYPOINT_IDX_ARR
    vel_indices = np.concatenate(
        [np.arange(NUM_POSE_LANDMARKS, dtype=np.int32), r_kp_idx, l_kp_idx]
    )
    vel_xy = np.zeros((t_len, len(vel_indices), 2), dtype=np.float32)
    for t in range(1, t_len):
        dt_step = max(float(seq.timestamps[t] - seq.timestamps[t - 1]), 0.02)
        both_valid = valid_53[t, vel_indices] & valid_53[t - 1, vel_indices]
        delta = (global_xy[t, vel_indices] - global_xy[t - 1, vel_indices]) / np.float32(
            dt_step
        )
        np.clip(delta, -8.0, 8.0, out=delta)
        delta *= np.float32(0.25)
        vel_xy[t, both_valid] = delta[both_valid]

    rel_offset = vel_offset + VELOCITY_DIM
    features[:, vel_offset:rel_offset] = vel_xy.reshape(t_len, VELOCITY_DIM)

    # Dilim D [232:244]: İlişkisel geometri & el/omuz varlık bayrakları (12)
    relational = np.zeros((t_len, RELATIONAL_DIM), dtype=np.float32)
    r_hand_wrist_slot = NUM_POSE_LANDMARKS
    l_hand_wrist_slot = NUM_POSE_LANDMARKS + NUM_HAND_LANDMARKS

    for t in range(t_len):
        if seq.right_hand_present[t]:
            rw = global_xy[t, r_hand_wrist_slot]
            rw_ok = True
        elif valid_53[t, POSE_RIGHT_WRIST]:
            rw = global_xy[t, POSE_RIGHT_WRIST]
            rw_ok = True
        else:
            rw = np.zeros(2, dtype=np.float32)
            rw_ok = False

        if seq.left_hand_present[t]:
            lw = global_xy[t, l_hand_wrist_slot]
            lw_ok = True
        elif valid_53[t, POSE_LEFT_WRIST]:
            lw = global_xy[t, POSE_LEFT_WRIST]
            lw_ok = True
        else:
            lw = np.zeros(2, dtype=np.float32)
            lw_ok = False

        if rw_ok and lw_ok:
            diff = rw - lw
            relational[t, 0] = float(np.clip(diff[0], -6.0, 6.0))
            relational[t, 1] = float(np.clip(diff[1], -6.0, 6.0))
            relational[t, 2] = float(np.clip(np.linalg.norm(diff), 0.0, 8.0))

        nose_ok = bool(valid_53[t, POSE_NOSE])
        if nose_ok:
            nose_pt = global_xy[t, POSE_NOSE]
            if rw_ok:
                relational[t, 3:5] = np.clip(rw - nose_pt, -6.0, 6.0)
            if lw_ok:
                relational[t, 5:7] = np.clip(lw - nose_pt, -6.0, 6.0)

        # Baş eğimi & yatay dönüşü
        le_ok = bool(valid_53[t, POSE_LEFT_EYE])
        re_ok = bool(valid_53[t, POSE_RIGHT_EYE])
        if le_ok and re_ok:
            eye_vec = global_xy[t, POSE_LEFT_EYE] - global_xy[t, POSE_RIGHT_EYE]
            eye_span = max(float(np.linalg.norm(eye_vec)), 0.05)
            relational[t, 7] = float(np.clip(eye_vec[1] / eye_span, -2.0, 2.0))

        if nose_ok:
            lr_ear_ok = bool(valid_53[t, POSE_LEFT_EAR] and valid_53[t, POSE_RIGHT_EAR])
            if lr_ear_ok:
                lx = float(global_xy[t, POSE_LEFT_EAR, 0])
                rx = float(global_xy[t, POSE_RIGHT_EAR, 0])
                span = max(abs(lx - rx), 0.05)
                relational[t, 8] = float(
                    np.clip((float(global_xy[t, POSE_NOSE, 0]) - 0.5 * (lx + rx)) / span, -2.0, 2.0)
                )
            elif le_ok and re_ok:
                lx = float(global_xy[t, POSE_LEFT_EYE, 0])
                rx = float(global_xy[t, POSE_RIGHT_EYE, 0])
                span = max(abs(lx - rx), 0.05)
                relational[t, 8] = float(
                    np.clip((float(global_xy[t, POSE_NOSE, 0]) - 0.5 * (lx + rx)) / span, -2.0, 2.0)
                )

        relational[t, 9] = 1.0 if seq.right_hand_present[t] else 0.0
        relational[t, 10] = 1.0 if seq.left_hand_present[t] else 0.0
        relational[t, 11] = 1.0 if sh_valid[t] else 0.0

    features[:, rel_offset:FEATURE_DIM] = relational
    return features


def sequence_quality_summary(
    raw: RawSequence, pose_conf_thresh: float = 0.15
) -> dict[str, float | int]:
    """Kayıt kalitesi ve hareket enerjisi özet metriklerini döndürür."""
    n = raw.num_frames
    dur = raw.duration_sec
    mean_fps = float((n - 1) / dur) if dur > 1e-6 and n > 1 else 0.0

    r_ratio = float(np.mean(raw.right_hand_present))
    l_ratio = float(np.mean(raw.left_hand_present))
    both_ratio = float(np.mean(raw.right_hand_present & raw.left_hand_present))

    sh_valid = (
        (raw.pose_xyc[:, POSE_LEFT_SHOULDER, 2] >= pose_conf_thresh)
        & (raw.pose_xyc[:, POSE_RIGHT_SHOULDER, 2] >= pose_conf_thresh)
    )
    head_valid = np.any(raw.pose_xyc[:, HEAD_SLOTS, 2] >= pose_conf_thresh, axis=1)

    energy = compute_motion_energy(raw, pose_conf_thresh=pose_conf_thresh)
    return {
        "num_frames": int(n),
        "duration_sec": round(dur, 3),
        "mean_fps": round(mean_fps, 2),
        "right_hand_ratio": round(r_ratio, 3),
        "left_hand_ratio": round(l_ratio, 3),
        "both_hands_ratio": round(both_ratio, 3),
        "shoulder_valid_ratio": round(float(np.mean(sh_valid)), 3),
        "head_valid_ratio": round(float(np.mean(head_valid)), 3),
        "mean_energy": round(float(np.mean(energy)), 3),
        "peak_energy": round(float(np.max(energy)), 3),
    }
