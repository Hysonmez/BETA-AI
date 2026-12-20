"""TİD v2 sızıntısız veri yükleyici, oturum-bazlı bölme ve ham eklem veri artırma."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.model_selection import train_test_split

from tid_v2.core.features import RawSequence, extract_sequence_features, load_raw_npz
from tid_v2.core.manifest import load_manifest
from tid_v2.core.schema import (
    FEATURE_DIM,
    POSE_LEFT_EAR,
    POSE_LEFT_ELBOW,
    POSE_LEFT_EYE,
    POSE_LEFT_SHOULDER,
    POSE_LEFT_WRIST,
    POSE_RIGHT_EAR,
    POSE_RIGHT_ELBOW,
    POSE_RIGHT_EYE,
    POSE_RIGHT_SHOULDER,
    POSE_RIGHT_WRIST,
    TARGET_SEQ_LEN,
)

_POSE_SWAP_PAIRS: tuple[tuple[int, int], ...] = (
    (POSE_LEFT_EYE, POSE_RIGHT_EYE),
    (POSE_LEFT_EAR, POSE_RIGHT_EAR),
    (POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER),
    (POSE_LEFT_ELBOW, POSE_RIGHT_ELBOW),
    (POSE_LEFT_WRIST, POSE_RIGHT_WRIST),
)


@dataclass
class SampleRecord:
    """Eğitim/doğrulama için belleğe alınmış tekil ham kayıt."""

    rel_path: str
    label: str
    source: str
    signer_id: str
    session_id: str
    review_status: str
    raw: RawSequence

    @property
    def group_key(self) -> tuple[str, str]:
        return (self.signer_id, self.session_id)


def load_approved_records(
    raw_root: Path | str,
    allowed_sources: Sequence[str] = ("webcam",),
    classes: Sequence[str] | None = None,
) -> tuple[list[SampleRecord], list[str]]:
    """Yalnızca approved ve allowed_sources içindeki ham kayıtları yükler."""
    root = Path(raw_root)
    allowed_set = {s.strip().lower() for s in allowed_sources if s.strip()}
    class_filter = set(classes) if classes else None

    entries = load_manifest(root, sync_existing=True)
    records: list[SampleRecord] = []
    found_classes: set[str] = set()

    for entry in entries:
        if entry.get("review_status") != "approved":
            continue
        source = str(entry.get("source", "")).strip().lower()
        if source not in allowed_set:
            continue
        label = str(entry.get("label", "")).strip()
        if not label or (class_filter is not None and label not in class_filter):
            continue

        npz_path = root / str(entry["rel_path"])
        if not npz_path.is_file():
            continue

        raw = load_raw_npz(npz_path)
        records.append(
            SampleRecord(
                rel_path=str(entry["rel_path"]),
                label=label,
                source=source,
                signer_id=str(entry.get("signer_id", "unknown")),
                session_id=str(entry.get("session_id", "s01")),
                review_status="approved",
                raw=raw,
            )
        )
        found_classes.add(label)

    if len(found_classes) < 2:
        raise ValueError(
            f"Eğitim için en az 2 onaylı ('approved') sınıf gereklidir; bulunan: {sorted(found_classes)}. "
            "Önce `1_collect_sequences.py` ile kayıt alın veya `2_inspect_dataset.py` ile onaylayın."
        )

    ordered_classes = (
        [c for c in classes if c in found_classes]
        if classes
        else sorted(found_classes)
    )
    return records, ordered_classes


def _all_classes_covered(records: Sequence[SampleRecord], classes: Sequence[str]) -> bool:
    present = {r.label for r in records}
    return all(c in present for c in classes)


def split_train_val_records(
    records: Sequence[SampleRecord],
    classes: Sequence[str],
    val_split: float = 0.2,
    seed: int = 42,
) -> tuple[list[SampleRecord], list[SampleRecord], str]:
    """Dış videoları yalnız train'de tutarak sızıntısız train/val bölmesi yapar."""
    webcam_recs = [r for r in records if r.source == "webcam"]
    ext_recs = [r for r in records if r.source != "webcam"]

    if webcam_recs:
        pool = webcam_recs
        extra_train = ext_recs
    else:
        pool = list(records)
        extra_train = []

    if len(pool) < 2:
        raise ValueError("Train/val bölmesi için en az 2 kayıt gereklidir.")

    rng = np.random.default_rng(seed)

    # 1) Oturum-bazlı (signer_id, session_id) bölme denemesi
    groups = sorted({r.group_key for r in pool})
    if len(groups) >= 2:
        order = list(range(len(groups)))
        rng.shuffle(order)
        target_val_n = max(1, int(round(len(pool) * val_split)))
        best_val_groups: set[tuple[str, str]] | None = None
        best_gap = 10**9

        # Tekli oturum adaylarından başlayarak hedef orana en yakın ve tüm sınıfları kapsayan bölmeyi seç
        for g_idx in order:
            cand_groups = {groups[g_idx]}
            cand_val = [r for r in pool if r.group_key in cand_groups]
            cand_train = [r for r in pool if r.group_key not in cand_groups] + extra_train
            if _all_classes_covered(cand_val, classes) and _all_classes_covered(cand_train, classes):
                gap = abs(len(cand_val) - target_val_n)
                if gap < best_gap:
                    best_gap = gap
                    best_val_groups = cand_groups

        if best_val_groups is not None:
            train_recs = [r for r in pool if r.group_key not in best_val_groups] + extra_train
            val_recs = [r for r in pool if r.group_key in best_val_groups]
            return train_recs, val_recs, "session_group"

    # 2) Tek oturumlu pilot veri: Stratified bölme
    indices = np.arange(len(pool))
    labels = np.asarray([r.label for r in pool])
    _, counts = np.unique(labels, return_counts=True)
    n_val = max(len(classes), int(round(len(pool) * val_split)))
    can_stratify = bool(
        np.all(counts >= 2)
        and n_val < len(pool)
        and (len(pool) - n_val) >= len(classes)
    )

    if can_stratify:
        tr_idx, va_idx = train_test_split(
            indices, test_size=val_split, random_state=seed, stratify=labels
        )
        split_mode = "stratified_single_session"
    else:
        tr_idx, va_idx = train_test_split(
            indices, test_size=val_split, random_state=seed, shuffle=True
        )
        split_mode = "random_fallback"

    train_recs = [pool[int(i)] for i in tr_idx] + extra_train
    val_recs = [pool[int(i)] for i in va_idx]
    return train_recs, val_recs, split_mode


def mirror_raw_sequence(raw: RawSequence) -> RawSequence:
    """Ham diziyi yatay aynalayıp sağ/sol pose ve el slotlarını takas eder."""
    out = raw.copy()
    n = out.num_frames

    # Pose x -> 1 - x (yalnızca geçerli noktalar)
    pose_valid = out.pose_xyc[:, :, 2] > 0.0
    out.pose_xyc[:, :, 0] = np.where(pose_valid, 1.0 - out.pose_xyc[:, :, 0], 0.0)
    for idx_a, idx_b in _POSE_SWAP_PAIRS:
        tmp = out.pose_xyc[:, idx_a, :].copy()
        out.pose_xyc[:, idx_a, :] = out.pose_xyc[:, idx_b, :]
        out.pose_xyc[:, idx_b, :] = tmp

    # Elleri aynala ve Right <-> Left takas et
    r_old = out.right_hand_xyc.copy()
    l_old = out.left_hand_xyc.copy()
    r_pres_old = out.right_hand_present.copy()
    l_pres_old = out.left_hand_present.copy()

    r_new = l_old
    l_new = r_old
    r_new_pres = l_pres_old
    l_new_pres = r_pres_old

    for t in range(n):
        if r_new_pres[t]:
            r_new[t, :, 0] = 1.0 - r_new[t, :, 0]
        else:
            r_new[t] = 0.0
        if l_new_pres[t]:
            l_new[t, :, 0] = 1.0 - l_new[t, :, 0]
        else:
            l_new[t] = 0.0

    out.right_hand_xyc = r_new
    out.left_hand_xyc = l_new
    out.right_hand_present = r_new_pres
    out.left_hand_present = l_new_pres
    return out


def augment_raw_sequence(
    raw: RawSequence,
    rng: np.random.Generator,
    allow_mirror: bool = False,
    pose_conf_thresh: float = 0.15,
) -> RawSequence:
    """Ham 53-eklem dizisi üzerinde fiziksel tutarlı veri artırma uygular."""
    out = raw.copy()

    # 1. Opsiyonel ayna simetrisi (Left <-> Right)
    if allow_mirror and float(rng.random()) < 0.5:
        out = mirror_raw_sequence(out)

    # 2. Zamansal kırpma/kaydırma (baş/sondan en fazla %10)
    n = out.num_frames
    if n >= 12:
        max_trim = max(1, int(math.floor(n * 0.10)))
        trim_start = int(rng.integers(0, max_trim + 1))
        trim_end = int(rng.integers(0, max_trim + 1))
        if (n - trim_start - trim_end) >= 8:
            out = out.slice_frames(trim_start, n - trim_end)
            n = out.num_frames

    # 3. Hız ölçekleme + hafif zaman bükme (time warp)
    ts = out.timestamps
    t0 = float(ts[0])
    dur = float(ts[-1] - t0)
    if n >= 2 and dur > 1e-4:
        norm_t = np.clip((ts - t0) / dur, 0.0, 1.0)
        gamma = float(rng.uniform(0.88, 1.14))
        speed_scale = float(rng.uniform(0.78, 1.28))
        out.timestamps = (np.power(norm_t, gamma) * (dur * speed_scale)).astype(np.float64)

    # 4. Omuz merkezi etrafında düzlem içi döndürme (±10°) + hafif en-boy ölçekleme
    sh_mask = (
        (out.pose_xyc[:, POSE_LEFT_SHOULDER, 2] >= pose_conf_thresh)
        & (out.pose_xyc[:, POSE_RIGHT_SHOULDER, 2] >= pose_conf_thresh)
    )
    if np.any(sh_mask):
        l_sh = out.pose_xyc[sh_mask, POSE_LEFT_SHOULDER, :2]
        r_sh = out.pose_xyc[sh_mask, POSE_RIGHT_SHOULDER, :2]
        pivot = np.mean((l_sh + r_sh) * 0.5, axis=0).astype(np.float32)
        ref_w = float(np.mean(np.linalg.norm(l_sh - r_sh, axis=1)))
    else:
        pivot = np.asarray([0.5, 0.45], dtype=np.float32)
        ref_w = 0.25

    angle = math.radians(float(rng.uniform(-10.0, 10.0)))
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rot = np.asarray([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    scale_x = float(rng.uniform(0.92, 1.08))
    scale_y = float(rng.uniform(0.92, 1.08))
    noise_std = np.float32(max(0.0005, 0.004 * ref_w))

    def _transform_points(arr_xyc: np.ndarray, mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        xy = arr_xyc[:, :, :2][mask] - pivot[None, :]
        xy[:, 0] *= scale_x
        xy[:, 1] *= scale_y
        xy = xy @ rot.T
        xy += rng.normal(0.0, float(noise_std), size=xy.shape).astype(np.float32)
        xy += pivot[None, :]
        arr_xyc[:, :, :2][mask] = xy

    _transform_points(out.pose_xyc, out.pose_xyc[:, :, 2] >= pose_conf_thresh)
    _transform_points(out.right_hand_xyc, np.broadcast_to(out.right_hand_present[:, None], (n, out.right_hand_xyc.shape[1])))
    _transform_points(out.left_hand_xyc, np.broadcast_to(out.left_hand_present[:, None], (n, out.left_hand_xyc.shape[1])))

    # 5. Düşük-FPS zamansal seyreltme simülasyonu (O1'deki 4-9 FPS akışına dayanıklılık)
    if n >= 14 and float(rng.random()) < 0.35:
        keep_n = int(rng.integers(7, min(15, n)))
        keep_idx = np.unique(np.round(np.linspace(0, n - 1, keep_n)).astype(np.int32))
        if len(keep_idx) >= 6:
            out = RawSequence(
                timestamps=out.timestamps[keep_idx].copy(),
                pose_xyc=out.pose_xyc[keep_idx].copy(),
                right_hand_xyc=out.right_hand_xyc[keep_idx].copy(),
                left_hand_xyc=out.left_hand_xyc[keep_idx].copy(),
                right_hand_present=out.right_hand_present[keep_idx].copy(),
                left_hand_present=out.left_hand_present[keep_idx].copy(),
                meta=dict(out.meta),
            )
            n = out.num_frames

    # 6. Akıllı el-kaybı dayanıklılığı (asla iki eli birden silmez; orijinal kayıtlar 2 elli korunur)
    def _hand_travel(xyc: np.ndarray, pres: np.ndarray) -> float:
        idx = np.flatnonzero(pres)
        if len(idx) < 2:
            return 0.0
        return float(np.sum(np.linalg.norm(np.diff(xyc[idx, 0, :2], axis=0), axis=1)))

    r_ratio = float(np.mean(out.right_hand_present))
    l_ratio = float(np.mean(out.left_hand_present))
    drop_roll = float(rng.random())

    if r_ratio >= 0.50 and l_ratio >= 0.50 and drop_roll < 0.28:
        # Tek-el düşürme: öncelikle daha az hareket eden (pasif) eli gizle (O1 tek-el/kadro dışı dayanıklılığı)
        r_tr = _hand_travel(out.right_hand_xyc, out.right_hand_present)
        l_tr = _hand_travel(out.left_hand_xyc, out.left_hand_present)
        quiet_is_left = l_tr <= r_tr
        drop_left = quiet_is_left if float(rng.random()) < 0.72 else (not quiet_is_left)
        if drop_left:
            out.left_hand_present[:] = False
            out.left_hand_xyc[:] = 0.0
        else:
            out.right_hand_present[:] = False
            out.right_hand_xyc[:] = 0.0
    elif n >= 8 and (r_ratio >= 0.50 or l_ratio >= 0.50) and drop_roll < 0.55:
        # Ağır aralıklı kopma (%30-%60 kare düşüşü, yalnızca bir elde)
        frac = float(rng.uniform(0.30, 0.60))
        drop_mask = rng.random(n) < frac
        if r_ratio >= 0.50 and l_ratio >= 0.50:
            drop_left = float(rng.random()) < 0.5
        else:
            drop_left = l_ratio >= 0.50 and r_ratio < 0.50
            # Tek el varsa onun yarısından fazlasını kaybetmemek için %35 ile sınırla
            drop_mask = rng.random(n) < min(frac, 0.35)
        if drop_left:
            out.left_hand_present[drop_mask] = False
            out.left_hand_xyc[drop_mask] = 0.0
        else:
            out.right_hand_present[drop_mask] = False
            out.right_hand_xyc[drop_mask] = 0.0
    elif n >= 8 and drop_roll < 0.80:
        # Kısa süreli (1-3 kare) rastgele el kaybı simülasyonu
        drop_len = int(rng.integers(1, min(4, n - 2)))
        start = int(rng.integers(1, max(2, n - drop_len - 1)))
        if float(rng.random()) < 0.5:
            out.right_hand_present[start : start + drop_len] = False
            out.right_hand_xyc[start : start + drop_len] = 0.0
        else:
            out.left_hand_present[start : start + drop_len] = False
            out.left_hand_xyc[start : start + drop_len] = 0.0

    # 7. O1 YOLOX-S-Pose alan kayması dayanıklılığı (eksik dirsek/bilek ve COCO omuz sapması)
    arm_slots = (POSE_LEFT_ELBOW, POSE_RIGHT_ELBOW, POSE_LEFT_WRIST, POSE_RIGHT_WRIST)
    arm_roll = float(rng.random())
    if arm_roll < 0.16:
        # Tüm kol/bilek pose eklemleri kayıp (NoArms — tek elle birleştiğinde dahi kararlı kalmalı)
        out.pose_xyc[:, list(arm_slots), :] = 0.0
    elif arm_roll < 0.42:
        # 1-3 kol/bilek eklemi kısmi veya tam kayıp
        for slot in arm_slots:
            if float(rng.random()) < 0.50:
                if float(rng.random()) < 0.55:
                    out.pose_xyc[:, slot, :] = 0.0
                else:
                    amask = rng.random(n) < float(rng.uniform(0.30, 0.70))
                    out.pose_xyc[amask, slot, :] = 0.0

    # 8. Hareket kapısı sınır/durulma uzaması (başta veya sonda kısa durağan kuyruk)
    if n >= 8 and float(rng.random()) < 0.22:
        pad_k = int(rng.integers(2, min(6, max(3, n // 4))))
        dt_avg = max(0.03, float(out.timestamps[-1] - out.timestamps[0]) / max(1, n - 1))
        if float(rng.random()) < 0.5:
            # Sonda durulma kuyruğu
            extra_ts = out.timestamps[-1] + np.arange(1, pad_k + 1, dtype=np.float64) * dt_avg
            out = RawSequence(
                timestamps=np.concatenate([out.timestamps, extra_ts]),
                pose_xyc=np.concatenate([out.pose_xyc, np.repeat(out.pose_xyc[-1:], pad_k, axis=0)], axis=0),
                right_hand_xyc=np.concatenate([out.right_hand_xyc, np.repeat(out.right_hand_xyc[-1:], pad_k, axis=0)], axis=0),
                left_hand_xyc=np.concatenate([out.left_hand_xyc, np.repeat(out.left_hand_xyc[-1:], pad_k, axis=0)], axis=0),
                right_hand_present=np.concatenate([out.right_hand_present, np.repeat(out.right_hand_present[-1:], pad_k, axis=0)], axis=0),
                left_hand_present=np.concatenate([out.left_hand_present, np.repeat(out.left_hand_present[-1:], pad_k, axis=0)], axis=0),
                meta=dict(out.meta),
            )
        else:
            # Başta pre-roll kuyruğu
            pre_ts = np.arange(pad_k, dtype=np.float64) * dt_avg
            shifted_ts = (out.timestamps - out.timestamps[0]) + pad_k * dt_avg
            out = RawSequence(
                timestamps=np.concatenate([pre_ts, shifted_ts]),
                pose_xyc=np.concatenate([np.repeat(out.pose_xyc[:1], pad_k, axis=0), out.pose_xyc], axis=0),
                right_hand_xyc=np.concatenate([np.repeat(out.right_hand_xyc[:1], pad_k, axis=0), out.right_hand_xyc], axis=0),
                left_hand_xyc=np.concatenate([np.repeat(out.left_hand_xyc[:1], pad_k, axis=0), out.left_hand_xyc], axis=0),
                right_hand_present=np.concatenate([np.repeat(out.right_hand_present[:1], pad_k, axis=0), out.right_hand_present], axis=0),
                left_hand_present=np.concatenate([np.repeat(out.left_hand_present[:1], pad_k, axis=0), out.left_hand_present], axis=0),
                meta=dict(out.meta),
            )

    return out


def build_feature_dataset(
    records: Sequence[SampleRecord],
    class_to_id: dict[str, int],
    augment_factor: int = 0,
    seed: int = 42,
    allow_mirror: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """SampleRecord listesinden (N, T, 1, F) float32 özellik ve (N,) int32 etiket üretir."""
    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    ys: list[int] = []

    for rec in records:
        cls_id = int(class_to_id[rec.label])
        feat = extract_sequence_features(rec.raw, target_len=TARGET_SEQ_LEN)
        xs.append(feat)
        ys.append(cls_id)

        for _ in range(max(0, int(augment_factor))):
            aug_raw = augment_raw_sequence(rec.raw, rng, allow_mirror=allow_mirror)
            aug_feat = extract_sequence_features(aug_raw, target_len=TARGET_SEQ_LEN)
            xs.append(aug_feat)
            ys.append(cls_id)

    X = np.stack(xs, axis=0).astype(np.float32).reshape(-1, TARGET_SEQ_LEN, 1, FEATURE_DIM)
    y = np.asarray(ys, dtype=np.int32)
    return X, y
