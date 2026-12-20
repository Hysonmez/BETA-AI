"""PyTorch Dataset, fiziksel veri artırma ve mekân bazlı veri sızıntısı denetimi."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.imu_onuc import (
    DEFAULT_FS,
    HPF_CUTOFF_HZ,
    WINDOW_SEC,
    compute_magnitude,
    extract_features,
    highpass_filter,
    resample_to_target,
)

LABEL_MAP = {
    "0": 0,
    "arka_plan": 0,
    "background": 0,
    "1": 1,
    "darbe_vurus": 1,
    "knock": 1,
    "impact": 1,
}


def parse_label(raw: str) -> int:
    key = str(raw).strip().lower()
    if key not in LABEL_MAP:
        raise ValueError(f"Geçersiz etiket: {raw}")
    return LABEL_MAP[key]


def load_metadata(metadata_path: str | Path) -> List[Dict[str, str]]:
    with open(metadata_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError(f"Metadata dosyası boş: {metadata_path}")
    return rows


def assert_no_location_leakage(rows: List[Dict[str, str]], allow_shared: bool = False) -> None:
    """train, val ve test kümeleri arasında ortak mekân (location) sızıntısını engeller."""
    by_split: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    for row in rows:
        split = row.get("split", "").strip().lower()
        loc = row.get("location", "").strip()
        if split in by_split and loc:
            by_split[split].add(loc)

    overlaps = []
    pairs = [("train", "test"), ("train", "val"), ("val", "test")]
    for a, b in pairs:
        common = by_split[a] & by_split[b]
        if common:
            overlaps.append(f"{a}<->{b}: {sorted(common)}")

    if overlaps:
        msg = "Veri sızıntısı tespit edildi (ortak location): " + "; ".join(overlaps)
        if allow_shared:
            print(f"[UYARI] {msg}")
        else:
            raise ValueError(msg)


def random_3d_rotation(accel_xyz: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """3x3 rastgele SO(3) rotasyon matrisiyle kartın enkazdaki duruş açısını çeşitlendirir."""
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return (accel_xyz @ Q.T).astype(np.float32)


def mix_with_noise_snr(
    signal_xyz: np.ndarray,
    noise_xyz: np.ndarray,
    snr_db: float,
    fs: int = DEFAULT_FS,
) -> np.ndarray:
    """5 Hz HPF sonrası RMS enerjisine göre sinyal + gürültüyü belirli SNR'da karıştırır."""
    sig = np.asarray(signal_xyz, dtype=np.float32)
    noi = np.asarray(noise_xyz, dtype=np.float32)
    if noi.shape[0] < sig.shape[0]:
        reps = int(np.ceil(sig.shape[0] / max(1, noi.shape[0])))
        noi = np.tile(noi, (reps, 1))
    noi = noi[: sig.shape[0]]

    sig_hp = compute_magnitude(highpass_filter(sig, fs=fs, cutoff=HPF_CUTOFF_HZ))
    noi_hp = compute_magnitude(highpass_filter(noi, fs=fs, cutoff=HPF_CUTOFF_HZ))

    sig_rms = float(np.sqrt(np.mean(sig_hp ** 2)))
    noi_rms = float(np.sqrt(np.mean(noi_hp ** 2)))
    if sig_rms < 1e-8 or noi_rms < 1e-8:
        return (sig + noi).astype(np.float32)

    target_ratio = 10.0 ** (float(snr_db) / 20.0)
    scale = sig_rms / (noi_rms * target_ratio)
    return (sig + scale * noi).astype(np.float32)


def random_time_shift(accel_xyz: np.ndarray, rng: np.random.Generator, max_frac: float = 0.20) -> np.ndarray:
    n = accel_xyz.shape[0]
    shift = int(rng.integers(-int(n * max_frac), int(n * max_frac) + 1))
    return np.roll(accel_xyz, shift=shift, axis=0)


def random_gain(accel_xyz: np.ndarray, rng: np.random.Generator, low: float = 0.25, high: float = 2.5) -> np.ndarray:
    gain = float(rng.uniform(low, high))
    return (accel_xyz * gain).astype(np.float32)


def add_mems_noise(accel_xyz: np.ndarray, rng: np.random.Generator, low_sigma: float = 0.0005, high_sigma: float = 0.003) -> np.ndarray:
    sigma = float(rng.uniform(low_sigma, high_sigma))
    noise = rng.normal(0.0, sigma, size=accel_xyz.shape).astype(np.float32)
    return (accel_xyz + noise).astype(np.float32)


class ClipCache:
    """NPZ kliplerini bellekte önbellekler ve hedef örnekleme hızına sabitler."""

    def __init__(self, data_dir: str | Path, target_fs: int = DEFAULT_FS) -> None:
        self.data_dir = Path(data_dir)
        self.target_fs = int(target_fs)
        self._cache: Dict[str, np.ndarray] = {}

    def get_accel(self, rel_path: str) -> np.ndarray:
        if rel_path in self._cache:
            return self._cache[rel_path]
        full_path = self.data_dir / rel_path
        if not full_path.exists():
            full_path = Path(rel_path)
        with np.load(full_path) as data:
            accel = np.asarray(data["accel"], dtype=np.float32)
            fs = int(data["fs"]) if "fs" in data else self.target_fs
        if fs != self.target_fs:
            accel = resample_to_target(accel, orig_fs=fs, target_fs=self.target_fs)
        self._cache[rel_path] = accel
        return accel


class SeismicWindowDataset(Dataset):
    """Pencere bazlı sismik eğitim/doğrulama/test veri seti."""

    def __init__(
        self,
        rows: List[Dict[str, str]],
        cache: ClipCache,
        frontend_mode: str = "full",
        augment: bool = False,
        snr_range: Tuple[float, float] = (-10.0, 20.0),
        seed: int = 42,
        target_fs: int = DEFAULT_FS,
        samples_per_epoch: Optional[int] = None,
    ) -> None:
        self.rows = rows
        self.cache = cache
        self.frontend_mode = frontend_mode
        self.augment = augment
        self.snr_range = snr_range
        self.target_fs = int(target_fs)
        self.win_n = int(round(self.target_fs * WINDOW_SEC))
        self.rng = np.random.default_rng(seed)

        self.items: List[Tuple[str, int]] = [
            (r["filepath"], parse_label(r["label"])) for r in rows
        ]
        self.neg_paths: List[str] = [p for p, y in self.items if y == 0]
        self.samples_per_epoch = samples_per_epoch or len(self.items)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _sample_window(self, accel: np.ndarray, random_crop: bool) -> np.ndarray:
        n = accel.shape[0]
        if n < self.win_n:
            out = np.zeros((self.win_n, 3), dtype=np.float32)
            out[:n] = accel
            return out
        if n == self.win_n:
            return accel.copy()
        if random_crop:
            start = int(self.rng.integers(0, n - self.win_n + 1))
        else:
            start = (n - self.win_n) // 2
        return accel[start : start + self.win_n].copy()

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        real_idx = idx % len(self.items)
        rel_path, label = self.items[real_idx]
        accel = self._sample_window(self.cache.get_accel(rel_path), random_crop=self.augment)

        if self.augment:
            accel = random_3d_rotation(accel, self.rng)
            accel = random_time_shift(accel, self.rng)
            accel = random_gain(accel, self.rng)
            if label == 1 and self.neg_paths and float(self.rng.random()) < 0.80:
                neg_path = self.neg_paths[int(self.rng.integers(0, len(self.neg_paths)))]
                neg_win = self._sample_window(self.cache.get_accel(neg_path), random_crop=True)
                neg_win = random_3d_rotation(neg_win, self.rng)
                snr_db = float(self.rng.uniform(self.snr_range[0], self.snr_range[1]))
                accel = mix_with_noise_snr(accel, neg_win, snr_db=snr_db, fs=self.target_fs)
            accel = add_mems_noise(accel, self.rng)

        feat = extract_features(accel, fs=self.target_fs, mode=self.frontend_mode, target_fs=self.target_fs)
        return torch.from_numpy(feat), torch.tensor(label, dtype=torch.long)
