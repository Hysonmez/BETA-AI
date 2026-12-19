#!/usr/bin/env python3
"""TAYF — canlı sinyal sınıflandırma demosu (terminal, üç kullanım şekli).

Yalnızca demo ve video içindir; değerlendirmede kullanılmaz.
Hedef ortam: Ubuntu 22.04, aarch64 (Cortex-A53), Python 3.10+ (ve Mac test ortamı).
Bağımlılık: yalnızca numpy + onnxruntime (curses/rich/scipy YOK).
Etik: Yalnızca sinyal türü belirlenir; demodülasyon yok, paket içeriği çözülmez, IQ kaydedilmez.

Kullanım örnekleri:
    python3 canli.py --merkez 145.5
    python3 canli.py --liste 162.0,136.9,446.1 --bekle 10
    python3 canli.py --aralik 118-137 --bekle 6
    python3 canli.py --dosya kayit.cu8 --dosya-merkez 162.25e6 --her 1
"""

from __future__ import annotations

import os

# ThreadPoolExecutor(max_workers=3) ile çekirdek çakışmasını önlemek için BLAS/OMP tek iş parçacıklı
for _env_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
import collections
import concurrent.futures
import csv
import json
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Deque, Dict, List, Optional, Sequence, TextIO, Tuple

import numpy as np
import onnxruntime as ort

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
for _candidate_dir in (SCRIPT_DIR, os.path.join(REPO_ROOT, "src"), os.path.join(REPO_ROOT, "egitim", "kart"), REPO_ROOT):
    if os.path.isfile(os.path.join(_candidate_dir, "onisleme.py")):
        if _candidate_dir not in sys.path:
            sys.path.insert(0, _candidate_dir)
        break

import onisleme  # noqa: E402

# --- Sabitler ---------------------------------------------------------------------------
SAMPLE_RATE_HZ = 2_400_000.0
CHUNK_DURATION_S = 0.5
CHUNK_SAMPLES = int(round(SAMPLE_RATE_HZ * CHUNK_DURATION_S))  # 1_200_000
CHUNK_BYTES = CHUNK_SAMPLES * 2  # 2_400_000 (uint8 I,Q)
OUT_SR_HZ = 50_000.0
OUT_SAMPLES = onisleme.WINDOW_SAMPLES  # 25_000
DECIM_STAGE1 = 8
DECIM_STAGE2 = 6
DECIM_TOTAL = DECIM_STAGE1 * DECIM_STAGE2  # 48
STAGE1_SAMPLES = CHUNK_SAMPLES // DECIM_STAGE1  # 150_000
TUNE_OFFSET_HZ = 250_000.0  # DC sızıntısı sinyallerin üstüne düşmesin diye

MIN_FREQ_MHZ = 24.0
MAX_FREQ_MHZ = 1766.0
TRAIN_MIN_MHZ = 88.0
TRAIN_MAX_MHZ = 165.0

CLIP_THRESHOLD = 0.001  # %0.1
V4_GAINS: Tuple[float, ...] = (
    0.9, 1.4, 2.7, 3.7, 7.7, 8.7, 12.5, 14.4, 15.7, 16.6,
    19.7, 20.7, 22.9, 25.4, 28.0, 29.7, 32.8, 33.8, 36.4, 37.2,
    38.6, 40.2, 42.1, 43.4, 43.9, 44.5, 48.0, 49.6,
)

# Tespit sabitleri (73×4096, 64 blok medyanı, 30/100 kHz bastırma)
DET_NFFT = 4096
DET_TOTAL_ROWS = 292
DET_ROW_STRIDE = 4  # 292 // 4 = 73 satır
DET_FLOOR_BLOCKS = 64  # 4096 / 64 = 64 bölme/blok
DET_MEAN_THRESH_DB = 8.0
DET_MAX_THRESH_DB = 12.0
DET_DC_EXCLUDE_HZ = 12_000.0
DET_BAND_HALF_HZ = 1_000_000.0
DET_MERGE_HZ = 30_000.0
DET_MERGE_FM_HZ = 100_000.0
DET_EPS = np.float32(1e-30)

# İki aşamalı çok fazlı FIR sabitleri (tamamı float32; çalışma zamanında scipy yok)
# 1. aşama ÷8 (2.4 MS/s -> 300 kS/s): 31 tap doğrusal fazlı Remez (≤25 kHz düz, ≥275 kHz 64.6 dB)
_H1_HALF_F32: Tuple[float, ...] = (
    -9.29389964e-04, -1.94673589e-03, -3.41950799e-03, -4.89319395e-03, -5.70556987e-03, -4.94496757e-03,
    -1.59598200e-03, 5.23254834e-03, 1.60459597e-02, 3.07255834e-02, 4.84022014e-02, 6.74760938e-02,
    8.58151987e-02, 1.01099208e-01, 1.11241207e-01, 1.14794642e-01,
)

# 2. aşama ÷6 (300 kS/s -> 50 kS/s): 271 tap doğrusal fazlı Remez (≤22 kHz düz, ≥25 kHz 60.5 dB)
_H2_HALF_F32: Tuple[float, ...] = (
    6.12549426e-04, 2.92217825e-04, 2.71611643e-04, 1.77357739e-04, 1.04951987e-05, -2.11199047e-04,
    -4.55354661e-04, -6.79140212e-04, -8.38325126e-04, -8.96044832e-04, -8.32838006e-04, -6.52194431e-04,
    -3.83178995e-04, -7.54831781e-05, 2.09117032e-04, 4.10780718e-04, 4.84246528e-04, 4.11008368e-04,
    2.04351309e-04, -9.00948144e-05, -4.03708516e-04, -6.58539007e-04, -7.87056226e-04, -7.47138518e-04,
    -5.34732360e-04, -1.86036152e-04, 2.24112126e-04, 6.03263848e-04, 8.59475404e-04, 9.21621395e-04,
    7.63307093e-04, 4.06656356e-04, -7.50428226e-05, -5.74463804e-04, -9.71956644e-04, -1.16479909e-03,
    -1.09224988e-03, -7.53698230e-04, -2.12423416e-04, 4.14904935e-04, 9.83219128e-04, 1.35202135e-03,
    1.41974865e-03, 1.15059258e-03, 5.87551738e-04, -1.52713852e-04, -9.03335225e-04, -1.48446381e-03,
    -1.74581935e-03, -1.60438754e-03, -1.06898730e-03, -2.44049661e-04, 6.89849490e-04, 1.51535054e-03,
    2.02682707e-03, 2.08274578e-03, 1.64186221e-03, 7.80168106e-04, -3.20333580e-04, -1.40960538e-03,
    -2.22502020e-03, -2.55447673e-03, -2.28990591e-03, -1.45981193e-03, -2.30306905e-04, 1.12654525e-03,
    2.29216204e-03, 2.97521031e-03, 2.98331585e-03, 2.27500545e-03, 9.78668686e-04, -6.28423761e-04,
    -2.17814511e-03, -3.29471100e-03, -3.68436985e-03, -3.21085635e-03, -1.93744351e-03, -1.23298320e-04,
    1.82737643e-03, 3.45351058e-03, 4.34493786e-03, 4.24377155e-03, 3.11486656e-03, 1.16842089e-03,
    -1.17685692e-03, -3.38077801e-03, -4.90462175e-03, -5.34002902e-03, -4.51501226e-03, -2.54970719e-03,
    1.54315654e-04, 2.99282768e-03, 5.29092830e-03, 6.46030391e-03, 6.14555040e-03, 4.32446459e-03,
    1.33512286e-03, -2.18112417e-03, -5.41282771e-03, -7.56075466e-03, -8.02986138e-03, -6.58572093e-03,
    -3.43619171e-03, 7.86261982e-04, 5.14391670e-03, 8.59452505e-03, 1.02315387e-02, 9.51013993e-03,
    6.40619872e-03, 1.46439474e-03, -4.28289874e-03, -9.51770321e-03, -1.29229845e-02, -1.34927295e-02,
    -1.07987020e-02, -5.14689367e-03, 2.41938839e-03, 1.02853989e-02, 1.65766794e-02, 1.95615608e-02,
    1.80637706e-02, 1.17977643e-02, 1.54743949e-03, -1.08620208e-02, -2.28114203e-02, -3.13203707e-02,
    -3.35934982e-02, -2.75787935e-02, -1.24304807e-02, 1.12199765e-02, 4.12467644e-02, 7.42835477e-02,
    1.06212124e-01, 1.32806301e-01, 1.50417209e-01, 1.56577885e-01,
)

DC_NOTCH_HALF_HZ = 2_000.0
STAGE1_BLOCK_ROWS = 30_000
STAGE2_BLOCK_ROWS = 6_250

# Kart varsayılanları (v3)
DEFAULT_EVERY_N = 2
DEFAULT_MAX_SIGNALS = 3
DEFAULT_VOTE_WINDOWS = 4
DEFAULT_MIN_SNR_DB = 6.0
DEFAULT_GAIN_DB = 36.4
MAX_WORKERS = 3

# Takip sabitleri
TRACK_MATCH_HZ = 5_000.0
TRACK_EXPIRE_S = 3.0
MAX_TABLE_ROWS = 10
MAX_RECENT_EVENTS = 5
QUEUE_MAX_CHUNKS = 2

RTL_SDR_BIN = os.environ.get("RTL_SDR_CMD", "rtl_sdr")
_CU8_LUT = (np.arange(256, dtype=np.float32) - np.float32(127.5)) / np.float32(127.5)

# ANSI renk kodları
ANSI_RESET = "\x1b[0m"
ANSI_BOLD = "\x1b[1m"
ANSI_DIM = "\x1b[2m"
ANSI_GREEN = "\x1b[32m"
ANSI_YELLOW = "\x1b[33m"
ANSI_MAGENTA = "\x1b[35m"
ANSI_CYAN = "\x1b[36m"
ANSI_GRAY = "\x1b[90m"
ANSI_WHITE = "\x1b[97m"

EIGHTH_BLOCKS = (" ", "▏", "▎", "▍", "▌", "▋", "▊", "▉", "█")

CSV_FIELDS = (
    "zaman",
    "olay",
    "merkez_mhz",
    "frekans_mhz",
    "sinif",
    "protokol",
    "guven",
    "snr_db",
    "kazanc_db",
    "not",
)


# --- Yardımcı doğrulama ve ayrıştırma fonksiyonları -------------------------------------
def resolve_asset(filename: str) -> str:
    """Model veya yardımcı dosyayı canli/, src/, model/, egitim/kart/ ya da kök klasörde arar."""
    for folder in (
        SCRIPT_DIR,
        os.path.join(REPO_ROOT, "model"),
        os.path.join(REPO_ROOT, "src"),
        os.path.join(REPO_ROOT, "egitim", "kart"),
        REPO_ROOT,
    ):
        cand = os.path.join(folder, filename)
        if os.path.isfile(cand):
            return cand
    return os.path.join(SCRIPT_DIR, filename)


def validate_freq_mhz(freq_mhz: float, label: str = "Frekans") -> float:
    if not np.isfinite(freq_mhz) or freq_mhz < MIN_FREQ_MHZ or freq_mhz > MAX_FREQ_MHZ:
        raise ValueError(
            f"{label} geçersiz ({freq_mhz} MHz). Geçerli aralık {MIN_FREQ_MHZ:.0f}–{MAX_FREQ_MHZ:.0f} MHz (RTL-SDR V4)."
        )
    return float(freq_mhz)


def parse_freq_list(text: str) -> List[float]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise ValueError("--liste en az bir frekans (MHz) içermelidir.")
    centers: List[float] = []
    for p in parts:
        try:
            val = float(p)
        except ValueError as exc:
            raise ValueError(f"--liste içinde geçersiz sayı: {p!r}") from exc
        centers.append(validate_freq_mhz(val, "--liste frekansı"))
    return centers


def parse_freq_range(text: str) -> Tuple[float, float, List[float]]:
    raw = text.strip().replace("–", "-")
    parts = [p.strip() for p in raw.split("-") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"--aralik biçimi 'başlangıç-bitiş' olmalıdır (ör. 118-137): {text!r}")
    try:
        start_mhz = float(parts[0])
        end_mhz = float(parts[1])
    except ValueError as exc:
        raise ValueError(f"--aralik sayıları okunamadı: {text!r}") from exc

    validate_freq_mhz(start_mhz, "--aralik başlangıcı")
    validate_freq_mhz(end_mhz, "--aralik bitişi")
    if end_mhz <= start_mhz:
        raise ValueError(f"--aralik bitişi ({end_mhz}) başlangıcından ({start_mhz}) büyük olmalıdır.")

    centers: List[float] = []
    k = 0
    while True:
        c = round(start_mhz + 0.9 + k * 2.0, 6)
        if c > end_mhz + 1e-6:
            break
        validate_freq_mhz(c, "--aralik adımı")
        centers.append(c)
        k += 1

    if not centers:
        raise ValueError(
            f"--aralik {start_mhz}-{end_mhz} çok dar: ilk merkez ({start_mhz + 0.9:.3f} MHz) bitişi ({end_mhz:.3f} MHz) aşıyor."
        )
    return start_mhz, end_mhz, centers


def parse_file_center_hz(value: Optional[float], cu8_path: str) -> float:
    """--dosya-merkez değerini (Hz veya <10000 ise MHz) ya da eşleşen .json'daki center_freq_hz'yi okur."""
    if value is None:
        json_path = os.path.splitext(cu8_path)[0] + ".json"
        if os.path.isfile(json_path):
            with open(json_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            if "center_freq_hz" in meta:
                value = float(meta["center_freq_hz"])
        if value is None:
            raise ValueError("--dosya ile birlikte --dosya-merkez verilmelidir (ör. --dosya-merkez 162.25e6).")
    val = float(value)
    hz = val * 1e6 if val < 10_000.0 else val
    validate_freq_mhz(hz / 1e6, "--dosya-merkez")
    return hz


def next_lower_v4_gain(current_gain: float) -> Optional[float]:
    """RTL-SDR V4 kazancını bir alt donanım adımına indirir; 0.9 dB'deyse None döner."""
    nearest_idx = min(range(len(V4_GAINS)), key=lambda i: abs(V4_GAINS[i] - current_gain))
    if nearest_idx == 0:
        return None
    return V4_GAINS[nearest_idx - 1]


def infer_protocol(cls_name: str, freq_mhz: float) -> str:
    """Modülasyon sınıfı + bilinen bant kuralıyla protokol adı döndürür (model çıktısı değildir)."""
    if cls_name == "veri_gmsk" and 161.95 <= freq_mhz <= 162.05:
        return "AIS"
    if cls_name == "veri_d8psk" and 136.7 <= freq_mhz <= 137.0:
        return "VDL2"
    if cls_name == "veri_msk" and 129.0 <= freq_mhz <= 137.0:
        return "ACARS"
    if cls_name == "veri_fsk" and 144.79 <= freq_mhz <= 144.81:
        return "APRS"
    if cls_name == "veri_fsk" and 161.0 <= freq_mhz <= 163.0:
        return "fsk_162"
    if cls_name == "wfm" and 87.5 <= freq_mhz <= 108.0:
        return "FM"
    if cls_name == "am_ses" and 118.0 <= freq_mhz <= 137.0:
        return "ATC/ATIS"
    return "—"


def class_color(cls_name: str) -> str:
    if cls_name.startswith("veri_"):
        return ANSI_CYAN
    if cls_name in ("am_ses", "tasiyici"):
        return ANSI_GREEN
    if cls_name == "wfm":
        return ANSI_MAGENTA
    if cls_name == "parazit":
        return ANSI_YELLOW
    if cls_name == "belirsiz":
        return ANSI_GRAY
    return ""


def summary_label(cls_name: str, proto: str) -> str:
    if proto and proto != "—":
        return proto
    if cls_name == "tasiyici":
        return "taşıyıcı"
    return cls_name


def format_conf_bar(conf: float, width: int = 10) -> str:
    c = max(0.0, min(1.0, float(conf)))
    eighths = int(round(c * width * 8))
    full = eighths // 8
    rem = eighths % 8
    if full >= width:
        return "█" * width
    bar = "█" * full
    if rem > 0:
        bar += EIGHTH_BLOCKS[rem]
        empty = width - full - 1
    else:
        empty = width - full
    return bar + ("░" * empty)


def format_dwell_bar(elapsed_s: float, total_s: float, width: int = 6) -> str:
    ratio = max(0.0, min(1.0, elapsed_s / max(total_s, 1e-6)))
    filled = int(round(ratio * width))
    return ("▓" * filled) + ("░" * (width - filled))


def cu8_bytes_to_iq_and_clip(raw_bytes: bytes) -> Tuple[np.ndarray, float]:
    """Ham uint8 I,Q baytlarını complex64 dizisine çevirir ve kırpılma oranını hesaplar."""
    u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
    n_bytes = (len(u8) // 2) * 2
    if n_bytes == 0:
        return np.empty(0, dtype=np.complex64), 0.0
    u8 = u8[:n_bytes]
    clipped = int(np.count_nonzero((u8 == 0) | (u8 == 255)))
    clip_frac = clipped / float(n_bytes)
    floats = _CU8_LUT[u8]
    return floats.view(np.complex64), clip_frac


# --- Saf NumPy DSP: Hızlı 73×4096 Tespit & İki Aşamalı Çok Fazlı Ondalama ---------------
@dataclass(frozen=True)
class DetectedSignal:
    freq_hz: float
    freq_offset_hz: float
    snr_db: float
    is_wfm_dome: bool = False


class SignalDetector:
    """Kart uyumlu hızlı tespit: (292, 4096)[::4], 64 blok medyanı, 30/100 kHz bastırma, --min-snr süzgeci."""

    def __init__(self, sample_rate_hz: float = SAMPLE_RATE_HZ, nfft: int = DET_NFFT) -> None:
        self.sr = float(sample_rate_hz)
        self.nfft = int(nfft)
        self.n_blocks = DET_FLOOR_BLOCKS
        self.block_len = self.nfft // self.n_blocks
        self.win = np.hanning(self.nfft).astype(np.float32)
        self.inv_win_norm = np.float32(1.0 / (float(self.win.sum()) ** 2))
        self.freqs_rel = np.fft.fftshift(np.fft.fftfreq(self.nfft, d=1.0 / self.sr)).astype(np.float64)
        self.df = self.sr / float(self.nfft)
        self.block_x = np.arange(self.n_blocks, dtype=np.float32) * np.float32(self.block_len) + np.float32(
            (self.block_len - 1) * 0.5
        )
        self.bin_x = np.arange(self.nfft, dtype=np.float32)
        self.fm_smooth_bins = max(3, int(round(40_000.0 / self.df)) | 1)

    def detect(
        self,
        iq: np.ndarray,
        tune_freq_hz: float,
        max_signals: int = DEFAULT_MAX_SIGNALS,
        display_center_hz: Optional[float] = None,
        min_snr_db: float = DEFAULT_MIN_SNR_DB,
    ) -> Tuple[List[DetectedSignal], int]:
        """Dönüş: (en_güçlü_tespitler, zayıf_tespit_sayısı)."""
        n_samples = len(iq)
        n_rows = min(DET_TOTAL_ROWS, n_samples // self.nfft)
        if n_rows <= 0:
            return [], 0

        center_hz = float(tune_freq_hz if display_center_hz is None else display_center_hz)

        # (292, 4096) -> yalnızca her 4. satır (73 satır, Hann, complex64)
        frames = iq[: n_rows * self.nfft].reshape(n_rows, self.nfft)[::DET_ROW_STRIDE] * self.win[None, :]
        spec = np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1)
        pwr = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32, copy=False) * self.inv_win_norm

        mean_p = pwr.mean(axis=0, dtype=np.float32)
        max_p = pwr.max(axis=0)
        mean_db = (np.float32(10.0) * np.log10(mean_p + DET_EPS)).astype(np.float32)
        max_db = (np.float32(10.0) * np.log10(max_p + DET_EPS)).astype(np.float32)

        # Taban: 64 blok medyanı + np.interp (tespit ve ekrandaki SNR aynı taban ölçüsünü kullanır)
        block_meds = np.median(mean_db.reshape(self.n_blocks, self.block_len), axis=1).astype(np.float32)
        floor_db = np.interp(self.bin_x, self.block_x, block_meds).astype(np.float32)

        # Dışlama: AYARLANAN frekansta DC ±12 kHz; gösterilen bant = merkez ±1.0 MHz
        freqs_abs = tune_freq_hz + self.freqs_rel
        valid = (
            (np.abs(self.freqs_rel) > DET_DC_EXCLUDE_HZ)
            & (np.abs(freqs_abs - center_hz) <= DET_BAND_HALF_HZ)
        )
        if not np.any(valid):
            return [], 0

        is_fm = 88e6 <= center_hz <= 108e6
        if is_fm:
            p10 = np.float32(np.percentile(floor_db[valid], 10))
            floor_fm = np.minimum(floor_db, p10)
            k = self.fm_smooth_bins
            pad = k // 2
            padded = np.pad(mean_db, pad, mode="edge")
            cs = np.empty(len(padded) + 1, dtype=np.float32)
            cs[0] = np.float32(0.0)
            np.cumsum(padded, out=cs[1:])
            sm_db = (cs[k:] - cs[:-k]) / np.float32(k)
            snr_mean = sm_db - floor_fm
            snr_max = max_db - floor_fm
            hit = valid & ((snr_mean >= DET_MEAN_THRESH_DB) | (snr_max >= DET_MAX_THRESH_DB))
            snr_score = snr_mean
            merge_hz = DET_MERGE_FM_HZ
        else:
            snr_mean = mean_db - floor_db
            snr_max = max_db - floor_db
            hit = valid & ((snr_mean >= DET_MEAN_THRESH_DB) | (snr_max >= DET_MAX_THRESH_DB))
            snr_score = np.where(snr_mean >= DET_MEAN_THRESH_DB, snr_mean, snr_max)
            merge_hz = DET_MERGE_HZ

        hit_idx = np.flatnonzero(hit)
        if len(hit_idx) == 0:
            return [], 0

        # Tepe bastırma: 30 kHz (FM'de 100 kHz) içindekileri en güçlüsünde birleştir, zayıfları süz
        order = hit_idx[np.argsort(snr_score[hit_idx])[::-1]]
        kept_freqs: List[float] = []
        selected: List[DetectedSignal] = []
        weak_count = 0

        for idx in order:
            i = int(idx)
            f_abs = float(freqs_abs[i])
            if any(abs(f_abs - kf) < merge_hz for kf in kept_freqs):
                continue
            kept_freqs.append(f_abs)
            snr_val = float(snr_score[i])
            if snr_val < min_snr_db:
                weak_count += 1
                continue
            if len(selected) < max_signals:
                selected.append(
                    DetectedSignal(
                        freq_hz=f_abs,
                        freq_offset_hz=float(self.freqs_rel[i]),
                        snr_db=snr_val,
                        is_wfm_dome=is_fm,
                    )
                )

        return selected, weak_count


def _reconstruct_symmetric_fir_f32(half_taps: Tuple[float, ...]) -> np.ndarray:
    half = np.asarray(half_taps, dtype=np.float32)
    h = np.concatenate([half, half[-2::-1]]).astype(np.float32)
    h /= np.sum(h, dtype=np.float32)
    return np.ascontiguousarray(h, dtype=np.float32)


def _build_polyphase_f32(h: np.ndarray, decim: int) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Tek uzunluklu simetrik float32 FIR'ı decim faza ayırır."""
    half = len(h) // 2
    j_min = (-half) // decim
    j_max = half // decim
    q = j_max - j_min + 1
    hp = np.zeros((q, decim), dtype=np.float32)
    for u in range(-half, half + 1):
        j = u // decim
        m = u - j * decim
        hp[j - j_min, m] = h[u + half]
    return np.ascontiguousarray(hp, dtype=np.float32), np.ascontiguousarray(hp.T, dtype=np.float32), j_min, q


class TwoStageChannelizer:
    """İki aşamalı çok fazlı ondalama (tamamı float32 / complex64):
    - Karıştırma: dışsal çarpım fazörüyle (np.exp 1.2M örnekte çağrılmaz).
    - 1. aşama ÷8 (2.4 MS/s → 300 kS/s): 31 tap, 8 faz, ≥64.6 dB @ 275 kHz.
    - 2. aşama ÷6 (300 kS/s → 50 kS/s): 271 tap, 6 faz, ≤22 kHz düz, ≥60.5 dB @ 25 kHz.
    """

    def __init__(
        self,
        chunk_samples: int = CHUNK_SAMPLES,
        sample_rate_hz: float = SAMPLE_RATE_HZ,
    ) -> None:
        self.n = int(chunk_samples)
        self.sr = float(sample_rate_hz)
        self.d1 = DECIM_STAGE1
        self.d2 = DECIM_STAGE2
        self.decim = DECIM_TOTAL
        self.n1 = self.n // self.d1  # 150_000
        self.m = self.n // self.decim  # 25_000
        self.out_sr = self.sr / float(self.decim)  # 50_000.0

        self.h1 = _reconstruct_symmetric_fir_f32(_H1_HALF_F32)  # 31 tap, float32
        self.h2 = _reconstruct_symmetric_fir_f32(_H2_HALF_F32)  # 271 tap, float32

        self.h1_poly, self.h1_T, self.j1_min, self.q1 = _build_polyphase_f32(self.h1, self.d1)
        self.h2_poly, self.h2_T, self.j2_min, self.q2 = _build_polyphase_f32(self.h2, self.d2)

        self._m1_idx = np.arange(self.d1, dtype=np.float64)
        self._j1_idx = np.arange(self.j1_min, self.j1_min + self.q1, dtype=np.float64)
        self._b_idx = np.arange(self.d2, dtype=np.float64)
        self._a_idx = np.arange(self.m, dtype=np.float64)
        self._freqs_out = np.fft.fftfreq(self.m, d=1.0 / self.out_sr).astype(np.float32)

    def stage1(self, iq: np.ndarray, freq_offset_hz: float) -> Tuple[np.ndarray, np.ndarray]:
        """Karıştırma (dışsal çarpım fazörü) + 1. aşama ÷8 çok fazlı süzme (2.4 MS/s → 300 kS/s)."""
        if len(iq) != self.n:
            buf = np.zeros(self.n, dtype=np.complex64)
            take = min(len(iq), self.n)
            buf[:take] = iq[:take]
            iq_src = buf
        else:
            iq_src = iq if iq.dtype == np.complex64 and iq.flags.c_contiguous else np.ascontiguousarray(iq, dtype=np.complex64)

        q1 = self.q1
        j1_min = self.j1_min
        n1 = self.n1
        has_shift = abs(freq_offset_hz) >= 1e-6

        # Karıştırma fazörünü (pm, pj) 1. aşama (16 × 2*q1) float32 matrisine katla (sıfır kopya okuma)
        w1 = np.empty((2 * self.d1, 2 * q1), dtype=np.float32)
        if has_shift:
            w = -2.0 * np.pi * (float(freq_offset_hz) / self.sr)
            phi_m = ((w * self._m1_idx) % (2.0 * np.pi)).astype(np.float32)
            phi_j = ((w * self.d1 * self._j1_idx) % (2.0 * np.pi)).astype(np.float32)
            pm = np.exp(np.complex64(1j) * phi_m)  # (8,) complex64
            pj = np.exp(np.complex64(1j) * phi_j)  # (q1,) complex64
            c = self.h1_poly * (pj[:, None] * pm[None, :])  # (q1, 8) complex64
            w1[0::2, :q1] = c.real.T
            w1[1::2, :q1] = -c.imag.T
            w1[0::2, q1:] = c.imag.T
            w1[1::2, q1:] = c.real.T
        else:
            w1[0::2, :q1] = self.h1_T
            w1[1::2, :q1] = np.float32(0.0)
            w1[0::2, q1:] = np.float32(0.0)
            w1[1::2, q1:] = self.h1_T

        iq_f32 = iq_src.view(np.float32).reshape(n1, 2 * self.d1)
        ar = np.zeros(n1, dtype=np.float32)
        ai = np.zeros(n1, dtype=np.float32)

        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            for s0 in range(0, n1, STAGE1_BLOCK_ROWS):
                s1 = min(n1, s0 + STAGE1_BLOCK_ROWS)
                p_blk = iq_f32[s0:s1] @ w1
                for idx_j in range(q1):
                    j = j1_min + idx_j
                    k0 = s0 - j
                    k1 = s1 - j
                    o0 = 0 if k0 < 0 else k0
                    o1 = n1 if k1 > n1 else k1
                    if o1 > o0:
                        p0 = o0 - k0
                        p1 = p0 + (o1 - o0)
                        ar[o0:o1] += p_blk[p0:p1, idx_j]
                        ai[o0:o1] += p_blk[p0:p1, q1 + idx_j]

        if has_shift:
            # Dışsal çarpımlı 150 000'lik fazör: np.exp yalnızca 25 000 + 6 örnekte çağrılır
            phi_b = ((w * self.d1 * self._b_idx) % (2.0 * np.pi)).astype(np.float32)
            phi_a = ((w * self.decim * self._a_idx) % (2.0 * np.pi)).astype(np.float32)
            pb = np.exp(np.complex64(1j) * phi_b)  # (6,) complex64
            pa = np.exp(np.complex64(1j) * phi_a)  # (25000,) complex64
            pk = (pa[:, None] * pb[None, :]).reshape(n1)  # (150000,) complex64
            pkr = pk.real
            pki = pk.imag
            y1_r = ar * pkr - ai * pki
            y1_i = ar * pki + ai * pkr
            return y1_r, y1_i

        return ar, ai

    def stage2(
        self,
        y1_r: np.ndarray,
        y1_i: np.ndarray,
        freq_offset_hz: float = 0.0,
        apply_dc_notch: bool = True,
    ) -> np.ndarray:
        """2. aşama ÷6 çok fazlı süzme (300 kS/s → 50 kS/s, ±22 kHz düz, ≥60.5 dB @ 25 kHz)."""
        m_out = self.m
        q2 = self.q2
        j2_min = self.j2_min
        h2_T = self.h2_T

        xr = y1_r.reshape(m_out, self.d2)
        xi = y1_i.reshape(m_out, self.d2)
        y2_r = np.zeros(m_out, dtype=np.float32)
        y2_i = np.zeros(m_out, dtype=np.float32)

        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            for s0 in range(0, m_out, STAGE2_BLOCK_ROWS):
                s1 = min(m_out, s0 + STAGE2_BLOCK_ROWS)
                pr = xr[s0:s1] @ h2_T
                pi = xi[s0:s1] @ h2_T
                for idx_j in range(q2):
                    j = j2_min + idx_j
                    k0 = s0 - j
                    k1 = s1 - j
                    o0 = 0 if k0 < 0 else k0
                    o1 = m_out if k1 > m_out else k1
                    if o1 > o0:
                        p0 = o0 - k0
                        p1 = p0 + (o1 - o0)
                        y2_r[o0:o1] += pr[p0:p1, idx_j]
                        y2_i[o0:o1] += pi[p0:p1, idx_j]

        iq_out = np.empty(m_out, dtype=np.complex64)
        iq_out.real = y2_r
        iq_out.imag = y2_i

        # Koşullu DC çentik: yalnızca DC (12–25 kHz) pencerenin içine düşerse
        if apply_dc_notch and abs(freq_offset_hz) <= self.out_sr / 2.0:
            dc_in_cut = np.float32(-freq_offset_hz)
            spec = np.fft.fft(iq_out)
            spec[np.abs(self._freqs_out - dc_in_cut) <= DC_NOTCH_HALF_HZ] = np.complex64(0.0)
            iq_out = np.fft.ifft(spec).astype(np.complex64)

        return iq_out

    def extract(self, iq: np.ndarray, freq_offset_hz: float, apply_dc_notch: bool = True) -> np.ndarray:
        y1_r, y1_i = self.stage1(iq, freq_offset_hz)
        return self.stage2(y1_r, y1_i, freq_offset_hz=freq_offset_hz, apply_dc_notch=apply_dc_notch)


# --- ONNX Sınıflandırıcı ----------------------------------------------------------------
class OnnxClassifier:
    def __init__(self, model_path: str, classes_path: str) -> None:
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"ONNX model dosyası bulunamadı: {model_path}")
        if not os.path.isfile(classes_path):
            raise FileNotFoundError(f"siniflar.json bulunamadı: {classes_path}")

        with open(classes_path, "r", encoding="utf-8") as fh:
            raw: Dict[str, str] = json.load(fh)
        self.classes: List[str] = [raw[str(i)] for i in range(len(raw))]
        self.model_label = os.path.splitext(os.path.basename(model_path))[0]

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict_probs(self, spec: np.ndarray) -> np.ndarray:
        inp = spec[None, None, :, :].astype(np.float32, copy=False)
        logits = self.session.run(None, {self.input_name: inp})[0][0]
        x = logits.astype(np.float32, copy=False)
        x = x - np.max(x)
        ex = np.exp(x)
        return (ex / np.sum(ex)).astype(np.float32)


def process_single_signal(
    iq: np.ndarray,
    det: DetectedSignal,
    channelizer: TwoStageChannelizer,
    classifier: OnnxClassifier,
) -> Tuple[float, float, np.ndarray, float, float, float]:
    """Tek bir sinyal için iki aşamalı kesme + spektrogram + ONNX çıkarımını çalıştırır."""
    t0 = time.perf_counter()
    cut_iq = channelizer.extract(iq, det.freq_offset_hz)
    t_cut_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    spec = onisleme.spektrogram(cut_iq)
    t_spec_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    probs = classifier.predict_probs(spec)
    t_onnx_ms = (time.perf_counter() - t0) * 1000.0

    return det.freq_hz, det.snr_db, probs, t_cut_ms, t_spec_ms, t_onnx_ms


# --- Takip ve Oylama --------------------------------------------------------------------
@dataclass
class Track:
    track_id: int
    freq_hz: float
    first_seen_clock: float
    last_seen_clock: float
    snr_db: float
    prob_history: Deque[np.ndarray]
    decision: str = "belirsiz"
    confidence: float = 0.0
    protocol: str = "—"
    detected_this_cycle: bool = True
    announced: bool = False


@dataclass
class EventItem:
    time_str: str
    kind: str  # "yeni" | "bitti" | "kazanç"
    freq_mhz: float
    detail: str
    extra: str


@dataclass
class CenterState:
    display_center_mhz: float
    tracks: List[Track] = field(default_factory=list)
    clock_s: float = 0.0
    visited: bool = False
    dwell_seen: Dict[int, Tuple[str, str]] = field(default_factory=dict)
    last_tour_counts: Dict[str, int] = field(default_factory=dict)


class SignalTracker:
    """Her merkez için ayrı iz tutan, ±5 kHz eşleştirmeli ve N-pencere oylamalı izleyici."""

    def __init__(
        self,
        centers_mhz: Sequence[float],
        classes: Sequence[str],
        threshold: float = 0.5,
        vote_windows: int = DEFAULT_VOTE_WINDOWS,
    ) -> None:
        self.classes = list(classes)
        self.threshold = float(threshold)
        self.vote_windows = max(1, int(vote_windows))
        self.centers: List[CenterState] = [CenterState(display_center_mhz=float(c)) for c in centers_mhz]
        self.recent_events: Deque[EventItem] = collections.deque(maxlen=MAX_RECENT_EVENTS)
        self._next_track_id = 1

    def begin_dwell(self, center_idx: int) -> None:
        st = self.centers[center_idx]
        st.visited = True
        st.dwell_seen = {}
        for tr in st.tracks:
            if tr.decision != "gurultu":
                st.dwell_seen[tr.track_id] = (tr.decision, tr.protocol)

    def end_dwell(self, center_idx: int) -> None:
        st = self.centers[center_idx]
        st.last_tour_counts = self._counts_from_seen(st.dwell_seen)

    def _counts_from_seen(self, seen: Dict[int, Tuple[str, str]]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for cls_name, proto in seen.values():
            if cls_name == "gurultu":
                continue
            lbl = summary_label(cls_name, proto)
            counts[lbl] = counts.get(lbl, 0) + 1
        return counts

    def add_gain_event(
        self,
        time_str: str,
        center_mhz: float,
        old_gain: float,
        new_gain: float,
        clip_frac: float,
    ) -> None:
        self.recent_events.appendleft(
            EventItem(
                time_str=time_str,
                kind="kazanç",
                freq_mhz=center_mhz,
                detail=f"{old_gain:.1f} → {new_gain:.1f} dB",
                extra=f"kırpılma %{clip_frac * 100.0:.2f}",
            )
        )

    def update(
        self,
        center_idx: int,
        observations: Sequence[Tuple[float, float, np.ndarray]],
        time_str: str,
        dt_s: float = CHUNK_DURATION_S,
    ) -> Tuple[List[Track], List[Track], int]:
        """Tek bir çevrimdeki gözlemleri (freq_hz, snr_db, probs) günceller."""
        st = self.centers[center_idx]
        st.visited = True
        st.clock_s += float(dt_s)
        now = st.clock_s

        for tr in st.tracks:
            tr.detected_this_cycle = False

        matched_ids = set()
        updated_this_cycle: List[Track] = []

        for freq_hz, snr_db, probs in observations:
            best_tr: Optional[Track] = None
            best_df = TRACK_MATCH_HZ + 1.0
            for tr in st.tracks:
                if tr.track_id in matched_ids:
                    continue
                df = abs(tr.freq_hz - freq_hz)
                if df <= TRACK_MATCH_HZ and df < best_df:
                    best_df = df
                    best_tr = tr

            if best_tr is not None:
                matched_ids.add(best_tr.track_id)
                best_tr.freq_hz = 0.7 * best_tr.freq_hz + 0.3 * freq_hz
                best_tr.last_seen_clock = now
                best_tr.snr_db = float(snr_db)
                best_tr.detected_this_cycle = True
                best_tr.prob_history.append(probs)
                tr = best_tr
            else:
                hist: Deque[np.ndarray] = collections.deque(maxlen=self.vote_windows)
                hist.append(probs)
                tr = Track(
                    track_id=self._next_track_id,
                    freq_hz=float(freq_hz),
                    first_seen_clock=now,
                    last_seen_clock=now,
                    snr_db=float(snr_db),
                    prob_history=hist,
                    detected_this_cycle=True,
                )
                self._next_track_id += 1
                st.tracks.append(tr)
                matched_ids.add(tr.track_id)

            avg_probs = np.mean(np.stack(list(tr.prob_history), axis=0), axis=0)
            top_idx = int(np.argmax(avg_probs))
            conf = float(avg_probs[top_idx])
            cls_name = "belirsiz" if conf < self.threshold else self.classes[top_idx]
            tr.decision = cls_name
            tr.confidence = conf
            tr.protocol = infer_protocol(cls_name, tr.freq_hz / 1e6)

            if tr.decision != "gurultu":
                st.dwell_seen[tr.track_id] = (tr.decision, tr.protocol)
                if not tr.announced:
                    tr.announced = True
                    lbl = f"{tr.decision} / {tr.protocol}" if tr.protocol != "—" else tr.decision
                    self.recent_events.appendleft(
                        EventItem(
                            time_str=time_str,
                            kind="yeni",
                            freq_mhz=tr.freq_hz / 1e6,
                            detail=lbl,
                            extra=f"{tr.confidence:.2f}",
                        )
                    )
            updated_this_cycle.append(tr)

        alive: List[Track] = []
        for tr in st.tracks:
            if (now - tr.last_seen_clock) >= TRACK_EXPIRE_S - 1e-6:
                if tr.announced and tr.decision != "gurultu":
                    dur_s = max(1, int(round(tr.last_seen_clock - tr.first_seen_clock + dt_s)))
                    lbl = f"{tr.decision} / {tr.protocol}" if tr.protocol != "—" else tr.decision
                    self.recent_events.appendleft(
                        EventItem(
                            time_str=time_str,
                            kind="bitti",
                            freq_mhz=tr.freq_hz / 1e6,
                            detail=lbl,
                            extra=f"{dur_s} sn sürdü",
                        )
                    )
            else:
                alive.append(tr)
        st.tracks = alive

        st.last_tour_counts = self._counts_from_seen(st.dwell_seen)

        noise_count = sum(1 for tr in st.tracks if tr.decision == "gurultu")
        visible = [tr for tr in st.tracks if tr.decision != "gurultu"]
        visible.sort(key=lambda tr: tr.freq_hz)
        return visible, updated_this_cycle, noise_count


# --- Veri Kaynakları (RTL-SDR ve Kayıtlı .cu8 Dosyası) ----------------------------------
class ChunkQueue:
    """En fazla 2 parça tutan, taşmada eskileri atan iş parçacığı güvenli kuyruk."""

    def __init__(self, max_items: int = QUEUE_MAX_CHUNKS) -> None:
        self._max_items = max_items
        self._cond = threading.Condition()
        self._buf: Deque[Tuple[int, Optional[bytes], float]] = collections.deque()
        self._gen = 0
        self.dropped_chunks = 0

    @property
    def generation(self) -> int:
        with self._cond:
            return self._gen

    def bump_generation(self) -> int:
        with self._cond:
            self._gen += 1
            self._buf.clear()
            self._cond.notify_all()
            return self._gen

    def put(self, gen: int, payload: Optional[bytes], read_ts: float) -> None:
        with self._cond:
            if gen != self._gen:
                return
            self._buf.append((gen, payload, read_ts))
            if payload is not None:
                while len(self._buf) > self._max_items:
                    if self._buf[0][1] is None:
                        break
                    self._buf.popleft()
                    self.dropped_chunks += 1
            self._cond.notify_all()

    def get(self, timeout: float = 0.5) -> Optional[Tuple[int, Optional[bytes], float]]:
        with self._cond:
            if not self._buf:
                self._cond.wait(timeout=timeout)
            if not self._buf:
                return None
            return self._buf.popleft()


def _read_exact(stream, n_bytes: int, stop_event: threading.Event) -> Optional[bytes]:
    chunks: List[bytes] = []
    remaining = n_bytes
    while remaining > 0 and not stop_event.is_set():
        part = stream.read(min(remaining, 262_144))
        if not part:
            return None
        chunks.append(part)
        remaining -= len(part)
    if remaining > 0 or stop_event.is_set():
        return None
    return b"".join(chunks)


class RtlSdrSource:
    """rtl_sdr alt sürecini yöneten ve her `every_n` parçadan birini kuyruğa koyan kaynak."""

    def __init__(self, queue: ChunkQueue, every_n: int = DEFAULT_EVERY_N) -> None:
        self.queue = queue
        self.every_n = max(1, int(every_n))
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_ev = threading.Event()
        self.last_error: Optional[str] = None

    def start(self, tune_freq_hz: float, gain_db: float) -> int:
        self.stop()
        gen = self.queue.bump_generation()
        self._stop_ev = threading.Event()
        self.last_error = None

        cmd = [
            RTL_SDR_BIN,
            "-f",
            str(int(round(tune_freq_hz))),
            "-s",
            str(int(round(SAMPLE_RATE_HZ))),
            "-g",
            f"{gain_db:.1f}",
            "-",
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=262_144,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"'{RTL_SDR_BIN}' komutu bulunamadı. librtlsdr (rtl-sdr) paketinin kurulu olduğundan emin olun."
            ) from exc

        self._proc = proc
        self._thread = threading.Thread(
            target=self._reader_loop,
            args=(proc, gen, self._stop_ev),
            daemon=True,
            name="rtl-sdr-reader",
        )
        self._thread.start()
        return gen

    def _reader_loop(self, proc: subprocess.Popen, gen: int, stop_ev: threading.Event) -> None:
        assert proc.stdout is not None
        settle = _read_exact(proc.stdout, CHUNK_BYTES, stop_ev)
        if settle is None:
            if not stop_ev.is_set():
                err = self._collect_stderr(proc)
                self.last_error = err or "rtl_sdr beklenmedik şekilde sonlandı (oturma aşaması)."
                self.queue.put(gen, None, time.perf_counter())
            return

        chunk_no = 0
        while not stop_ev.is_set():
            raw = _read_exact(proc.stdout, CHUNK_BYTES, stop_ev)
            if raw is None:
                if not stop_ev.is_set():
                    err = self._collect_stderr(proc)
                    self.last_error = err or "rtl_sdr akışı kesildi."
                    self.queue.put(gen, None, time.perf_counter())
                return
            if chunk_no % self.every_n == 0:
                self.queue.put(gen, raw, time.perf_counter())
            chunk_no += 1

    @staticmethod
    def _collect_stderr(proc: subprocess.Popen) -> str:
        if proc.stderr is None:
            return ""
        try:
            data = proc.stderr.read()
            if not data:
                return ""
            lines = [ln.strip() for ln in data.decode(errors="replace").splitlines() if ln.strip()]
            return " | ".join(lines[-3:])
        except Exception:
            return ""

    def stop(self) -> None:
        self._stop_ev.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.0)
            except Exception:
                pass
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
        th = self._thread
        self._thread = None
        if th is not None and th.is_alive():
            th.join(timeout=1.5)


class FileReplaySource:
    """Kayıtlı .cu8 dosyasını ayrı thread'de gerçek zamanlı hızda oynatır (--her ile seyreltmeli)."""

    def __init__(
        self,
        queue: ChunkQueue,
        cu8_path: str,
        realtime: bool = True,
        every_n: int = DEFAULT_EVERY_N,
    ) -> None:
        if not os.path.isfile(cu8_path):
            raise FileNotFoundError(f".cu8 dosyası bulunamadı: {cu8_path}")
        self.queue = queue
        self.cu8_path = cu8_path
        self.realtime = realtime
        self.every_n = max(1, int(every_n))
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.last_error: Optional[str] = None

    def start(self) -> int:
        self.stop()
        gen = self.queue.bump_generation()
        self._stop_ev = threading.Event()
        self._thread = threading.Thread(
            target=self._reader_loop,
            args=(gen, self._stop_ev),
            daemon=True,
            name="cu8-file-reader",
        )
        self._thread.start()
        return gen

    def _reader_loop(self, gen: int, stop_ev: threading.Event) -> None:
        try:
            with open(self.cu8_path, "rb") as fh:
                t_start = time.monotonic()
                chunk_idx = 0
                while not stop_ev.is_set():
                    raw = fh.read(CHUNK_BYTES)
                    if len(raw) < CHUNK_BYTES:
                        break
                    chunk_idx += 1
                    if self.realtime:
                        target_t = t_start + chunk_idx * CHUNK_DURATION_S
                        wait_s = target_t - time.monotonic()
                        if wait_s > 0:
                            if stop_ev.wait(timeout=wait_s):
                                return
                    if (chunk_idx - 1) % self.every_n == 0:
                        self.queue.put(gen, raw, time.perf_counter())
        except Exception as exc:
            self.last_error = str(exc)
        finally:
            if not stop_ev.is_set():
                self.queue.put(gen, None, time.perf_counter())

    def stop(self) -> None:
        self._stop_ev.set()
        th = self._thread
        self._thread = None
        if th is not None and th.is_alive():
            th.join(timeout=1.5)


# --- CSV Kaydedici (yalnızca kararlar ve kazanç olayları; IQ ASLA yazılmaz) -------------
class DecisionLogger:
    def __init__(self, path: str) -> None:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        is_new = not os.path.exists(path) or os.path.getsize(path) == 0
        self._fh: TextIO = open(path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=CSV_FIELDS)
        if is_new:
            self._writer.writeheader()
            self._fh.flush()

    def log_decision(
        self,
        timestamp: str,
        center_mhz: float,
        track: Track,
        gain_db: float,
    ) -> None:
        self._writer.writerow(
            {
                "zaman": timestamp,
                "olay": "karar",
                "merkez_mhz": f"{center_mhz:.3f}",
                "frekans_mhz": f"{track.freq_hz / 1e6:.6f}",
                "sinif": track.decision,
                "protokol": track.protocol,
                "guven": f"{track.confidence:.4f}",
                "snr_db": f"{track.snr_db:.2f}",
                "kazanc_db": f"{gain_db:.1f}",
                "not": "",
            }
        )
        self._fh.flush()

    def log_gain_drop(
        self,
        timestamp: str,
        center_mhz: float,
        old_gain: float,
        new_gain: float,
        clip_frac: float,
    ) -> None:
        self._writer.writerow(
            {
                "zaman": timestamp,
                "olay": "kazanc_dusuruldu",
                "merkez_mhz": f"{center_mhz:.3f}",
                "frekans_mhz": "",
                "sinif": "",
                "protokol": "",
                "guven": "",
                "snr_db": "",
                "kazanc_db": f"{new_gain:.1f}",
                "not": f"{old_gain:.1f}->{new_gain:.1f} dB (kirpilma %{clip_frac * 100.0:.3f})",
            }
        )
        self._fh.flush()

    def close(self) -> None:
        try:
            self._fh.flush()
            self._fh.close()
        except Exception:
            pass


# --- Ekran Çizimi (ANSI kaçış kodları, titreşimsiz tek yazım) ---------------------------
@dataclass
class StepTimings:
    read_ms: float = 0.0
    detect_ms: float = 0.0
    parallel_ms: float = 0.0
    chan_ms: float = 0.0
    spec_ms: float = 0.0
    onnx_ms: float = 0.0
    total_ms: float = 0.0
    n_signals: int = 0
    weak_count: int = 0


def render_screen(
    mode: str,  # "SABİT" | "LİSTE" | "ARALIK" | "DOSYA"
    centers_mhz: Sequence[float],
    center_idx: int,
    range_bounds: Optional[Tuple[float, float]],
    gain_db: float,
    dwell_elapsed_s: float,
    dwell_total_s: float,
    cycle_ms: float,
    budget_ms: int,
    dropped_chunks: int,
    noise_count: int,
    weak_count: int,
    model_label: str,
    visible_tracks: Sequence[Track],
    center_clock_s: float,
    cycle_dt_s: float,
    recent_events: Sequence[EventItem],
    tracker: SignalTracker,
    gain_warning: Optional[str],
    timings: Optional[StepTimings],
    now_str: str,
) -> str:
    width = 78
    sep = " " + ("─" * width)
    center_mhz = centers_mhz[center_idx]
    lines: List[str] = []

    # Başlık 1
    left_title = " TAYF · canlı sinyal sınıflandırma"
    pad_t = max(1, (width + 1) - len(left_title) - len(now_str))
    lines.append(f"{ANSI_BOLD}{left_title}{' ' * pad_t}{now_str}{ANSI_RESET}")

    # Başlık 2 (Moda göre)
    if mode in ("SABİT", "DOSYA"):
        b_lo = center_mhz - 1.0
        b_hi = center_mhz + 1.0
        mode_tag = "SABİT" if mode == "SABİT" else "DOSYA"
        lines.append(
            f" Mod: {mode_tag:<5s}   Merkez: {center_mhz:.3f} MHz   "
            f"Bant: {b_lo:.2f}–{b_hi:.2f} MHz   Kazanç: {gain_db:.1f} dB"
        )
    elif mode == "ARALIK" and range_bounds is not None:
        r_lo, r_hi = range_bounds
        dbar = format_dwell_bar(dwell_elapsed_s, dwell_total_s)
        el_i = int(round(dwell_elapsed_s))
        tot_i = int(round(dwell_total_s))
        lines.append(
            f" Mod: ARALIK {center_idx + 1}/{len(centers_mhz)} ({r_lo:.1f}–{r_hi:.1f} MHz)   "
            f"Merkez: {center_mhz:.3f} MHz   Kazanç: {gain_db:.1f} dB   {dbar} {el_i}/{tot_i} sn"
        )
    else:
        dbar = format_dwell_bar(dwell_elapsed_s, dwell_total_s)
        el_i = int(round(dwell_elapsed_s))
        tot_i = int(round(dwell_total_s))
        lines.append(
            f" Mod: LİSTE {center_idx + 1}/{len(centers_mhz)}   "
            f"Merkez: {center_mhz:.3f} MHz   Kazanç: {gain_db:.1f} dB   {dbar} {el_i}/{tot_i} sn"
        )

    # Başlık 3 (Durum: zayıf tespit sayacı dahil)
    lines.append(
        f" Çevrim: {cycle_ms:3.0f}/{budget_ms} ms   Atlanan: {dropped_chunks}   "
        f"Gürültü: {noise_count}   Zayıf: {weak_count}   Model: {model_label} (CPU)"
    )

    # İsteğe bağlı --olcum satırı
    if timings is not None:
        lines.append(
            f"{ANSI_DIM} Ölçüm (ms): okuma {timings.read_ms:.1f} · tespit {timings.detect_ms:.1f} · "
            f"paralel {timings.parallel_ms:.1f} (kes {timings.chan_ms:.1f} / sp {timings.spec_ms:.1f} / "
            f"onnx {timings.onnx_ms:.1f}) · top {timings.total_ms:.1f} ({timings.n_signals} sinyal){ANSI_RESET}"
        )

    # Uyarılar (yalnızca gerektiğinde)
    if gain_warning:
        lines.append(f"{ANSI_YELLOW} ⚠ {gain_warning}{ANSI_RESET}")
    if center_mhz < TRAIN_MIN_MHZ or center_mhz > TRAIN_MAX_MHZ:
        lines.append(
            f"{ANSI_YELLOW} ⚠ {center_mhz:.3f} MHz eğitim verisinin dışında "
            f"({TRAIN_MIN_MHZ:.0f}–{TRAIN_MAX_MHZ:.0f} MHz) — sonuçlar güvenilir olmayabilir{ANSI_RESET}"
        )

    lines.append(sep)
    lines.append(f"{ANSI_BOLD}  FREKANS (MHz)  SINIF        PROTOKOL   GÜVEN            SNR     SÜRE{ANSI_RESET}")

    shown = visible_tracks[:MAX_TABLE_ROWS]
    if not shown:
        lines.append(f"{ANSI_DIM}  (aktif sinyal yok){ANSI_RESET}")
    else:
        for tr in shown:
            f_mhz = tr.freq_hz / 1e6
            cls_col = class_color(tr.decision)
            bar = format_conf_bar(tr.confidence, 10)
            dur_s = max(1, int(round(center_clock_s - tr.first_seen_clock + cycle_dt_s)))
            dot = "  ●" if tr.detected_this_cycle else ""
            row = (
                f"  {f_mhz:9.3f}      "
                f"{cls_col}{tr.decision:<12s}{ANSI_RESET} "
                f"{tr.protocol:<10s} "
                f"{tr.confidence:4.2f} {cls_col}{bar}{ANSI_RESET}  "
                f"{tr.snr_db:3.0f} dB  {dur_s:2d} sn{dot}"
            )
            lines.append(row)

    lines.append(sep)
    lines.append(f"{ANSI_BOLD}  Son olaylar{ANSI_RESET}")
    if not recent_events:
        lines.append(f"{ANSI_DIM}  (henüz olay yok){ANSI_RESET}")
    else:
        for ev in list(recent_events)[:MAX_RECENT_EVENTS]:
            if ev.kind == "yeni":
                k_col = ANSI_GREEN
            elif ev.kind == "bitti":
                k_col = ANSI_GRAY
            else:
                k_col = ANSI_YELLOW
            lines.append(
                f"  {ev.time_str}  {k_col}{ev.kind:<6s}{ANSI_RESET}  "
                f"{ev.freq_mhz:7.3f} MHz  {ev.detail:<20s} {ev.extra}"
            )

    if mode in ("LİSTE", "ARALIK"):
        lines.append(sep)
        lines.append(f"{ANSI_BOLD}  Tarama özeti (son tur){ANSI_RESET}")
        n_c = len(tracker.centers)
        if n_c <= 10:
            win_start, win_end = 0, n_c
        else:
            win_start = max(0, min(center_idx - 4, n_c - 10))
            win_end = win_start + 10
        for idx in range(win_start, win_end):
            st = tracker.centers[idx]
            prefix = "  ►  " if idx == center_idx else "     "
            if not st.visited:
                summary_txt = f"{ANSI_DIM}—{ANSI_RESET}"
                plain_len = 1
            elif not st.last_tour_counts:
                summary_txt = f"{ANSI_DIM}sinyal yok{ANSI_RESET}"
                plain_len = 10
            else:
                items = sorted(st.last_tour_counts.items(), key=lambda kv: (-kv[1], kv[0]))
                plain = " · ".join(f"{lbl} ×{cnt}" for lbl, cnt in items)
                summary_txt = plain
                plain_len = len(plain)
            if idx == center_idx:
                pad_s = max(2, 46 - plain_len)
                lines.append(
                    f"{ANSI_BOLD}{prefix}{st.display_center_mhz:7.3f}  {summary_txt}"
                    f"{' ' * pad_s}← şu an{ANSI_RESET}"
                )
            else:
                lines.append(f"{prefix}{st.display_center_mhz:7.3f}  {summary_txt}")

    lines.append(sep)
    lines.append(
        f"{ANSI_DIM}  Yalnızca sinyal türü belirlenir; içerik çözülmez, IQ kaydedilmez.   Ctrl+C: çıkış{ANSI_RESET}"
    )

    body = "\n".join(line + "\x1b[K" for line in lines)
    return "\x1b[H" + body + "\x1b[J"


def print_plain_lines(
    now_str: str,
    center_mhz: float,
    updated_tracks: Sequence[Track],
    gain_warning: Optional[str],
    timings: Optional[StepTimings],
) -> None:
    if gain_warning:
        print(f"{now_str} | UYARI | {gain_warning}", flush=True)
    for tr in updated_tracks:
        if tr.decision == "gurultu":
            continue
        print(
            f"{now_str} | merkez={center_mhz:.3f} MHz | f={tr.freq_hz / 1e6:.3f} MHz | "
            f"sinif={tr.decision:<10s} | protokol={tr.protocol:<8s} | "
            f"guven={tr.confidence:.2f} | snr={tr.snr_db:4.1f} dB",
            flush=True,
        )
    if timings is not None:
        print(
            f"{now_str} | OLCUM | okuma={timings.read_ms:.1f}ms tespit={timings.detect_ms:.1f}ms "
            f"paralel={timings.parallel_ms:.1f}ms (kes={timings.chan_ms:.1f}ms sp={timings.spec_ms:.1f}ms "
            f"onnx={timings.onnx_ms:.1f}ms) toplam={timings.total_ms:.1f}ms "
            f"sinyal={timings.n_signals} zayif={timings.weak_count}",
            flush=True,
        )


def print_timing_summary(history: Sequence[StepTimings], dropped: int) -> None:
    if not history:
        return
    n = len(history)
    tot_weak = sum(t.weak_count for t in history)
    print("\n--- TAYF Ölçüm Özeti ---")
    print(f"İşlenen çevrim: {n} | Atlanan parça: {dropped} | Zayıf elenen tespit: {tot_weak}")
    for label, attr in (
        ("Okuma (cu8+kırpılma)", "read_ms"),
        ("Tespit (73×4096+blk)", "detect_ms"),
        ("Paralel (kes+sp+onnx)", "parallel_ms"),
        ("  ├─ Kesme (toplam CPU)", "chan_ms"),
        ("  ├─ Spektro (top CPU)", "spec_ms"),
        ("  └─ ONNX (toplam CPU)", "onnx_ms"),
        ("TOPLAM çevrim", "total_ms"),
    ):
        vals = np.asarray([getattr(t, attr) for t in history], dtype=np.float64)
        print(
            f"  {label:<22s}: ort={vals.mean():6.2f} ms | "
            f"p50={np.percentile(vals, 50):6.2f} ms | "
            f"p95={np.percentile(vals, 95):6.2f} ms | "
            f"maks={vals.max():6.2f} ms"
        )
    sigs = np.asarray([t.n_signals for t in history], dtype=np.float64)
    print(f"  Sinyal/çevrim         : ort={sigs.mean():.2f} | maks={int(sigs.max())}")


# --- CLI ve Ana Akış --------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="canli.py",
        description="TAYF canlı sinyal sınıflandırma demosu (yalnızca numpy + onnxruntime).",
    )
    mode_grp = p.add_mutually_exclusive_group(required=False)
    mode_grp.add_argument("--merkez", type=float, help="Tek merkez frekansı (MHz), ör. 145.5")
    mode_grp.add_argument("--liste", type=str, help="Virgüllü merkez frekansları (MHz), ör. 162.0,136.9,446.1")
    mode_grp.add_argument("--aralik", type=str, help="Tarama aralığı (MHz), ör. 118-137")

    p.add_argument("--bekle", type=float, default=10.0, help="Liste/aralık modunda merkez başına bekleme süresi (sn)")
    p.add_argument(
        "--kazanc",
        type=float,
        default=DEFAULT_GAIN_DB,
        help="RTL-SDR kazancı (dB, varsayılan 36.4; 0 YASAK)",
    )
    p.add_argument("--esik", type=float, default=0.5, help="Belirsiz güven eşiği (varsayılan 0.5)")
    p.add_argument(
        "--min-snr",
        type=float,
        default=DEFAULT_MIN_SNR_DB,
        help="En düşük tespit SNR eşiği (dB, varsayılan 6.0; altındakiler kesilmez ve 'zayıf' sayılır)",
    )
    p.add_argument(
        "--her",
        type=int,
        default=DEFAULT_EVERY_N,
        help="Her N adet 0.5 sn parçadan birini işle (kart varsayılanı: 2; Mac için 1 kullanılabilir)",
    )
    p.add_argument(
        "--maks-sinyal",
        type=int,
        default=DEFAULT_MAX_SIGNALS,
        help="Çevrim başına en fazla sinyal sayısı (varsayılan 3)",
    )
    p.add_argument(
        "--oylama",
        type=int,
        default=DEFAULT_VOTE_WINDOWS,
        help="Oylama pencere sayısı (varsayılan 4)",
    )
    p.add_argument("--kayit", type=str, default=None, help="Kararları ve kazanç olaylarını yazacak CSV yolu")
    p.add_argument("--sade", action="store_true", help="ANSI tablo yerine her karar için tek satır çıktı")
    p.add_argument("--olcum", action="store_true", help="Adım sürelerini göster ve çıkışta özetle")
    p.add_argument("--dosya", type=str, default=None, help="SDR yerine oynatılacak kayıtlı .cu8 dosyası")
    p.add_argument(
        "--dosya-merkez",
        type=float,
        default=None,
        help="--dosya için merkez frekans (Hz, ör. 162.25e6; verilmezse eşleşen .json okunur)",
    )
    p.add_argument("--model", type=str, default=None, help="ONNX model yolu (varsayılan: model_v2b.onnx)")
    p.add_argument("--siniflar", type=str, default=None, help="siniflar.json yolu")
    return p


def parse_and_validate_args(
    argv: Optional[Sequence[str]] = None,
) -> Tuple[argparse.Namespace, str, List[float], Optional[Tuple[float, float]], Optional[float]]:
    parser = build_parser()
    args = parser.parse_args(argv)

    has_live_mode = any(x is not None for x in (args.merkez, args.liste, args.aralik))
    if args.dosya is not None:
        if has_live_mode:
            parser.error("--dosya ile --merkez/--liste/--aralik birlikte kullanılamaz.")
        try:
            file_center_hz = parse_file_center_hz(args.dosya_merkez, args.dosya)
        except ValueError as exc:
            parser.error(str(exc))
        mode = "DOSYA"
        centers_mhz = [file_center_hz / 1e6]
        range_bounds = None
    else:
        if not has_live_mode:
            parser.error("--merkez, --liste veya --aralik seçeneklerinden tam olarak biri zorunludur (veya --dosya).")
        file_center_hz = None
        try:
            if args.merkez is not None:
                mode = "SABİT"
                centers_mhz = [validate_freq_mhz(args.merkez, "--merkez")]
                range_bounds = None
            elif args.liste is not None:
                mode = "LİSTE"
                centers_mhz = parse_freq_list(args.liste)
                range_bounds = None
            else:
                mode = "ARALIK"
                r_lo, r_hi, centers_mhz = parse_freq_range(args.aralik)
                range_bounds = (r_lo, r_hi)
        except ValueError as exc:
            parser.error(str(exc))

    if not np.isfinite(args.kazanc) or args.kazanc <= 0.0:
        parser.error("--kazanc 0 veya negatif olamaz (0 = otomatik kazanç, YASAK). En düşük V4 adımı 0.9 dB.")
    if args.kazanc > 50.0:
        parser.error(f"--kazanc çok yüksek ({args.kazanc} dB). RTL-SDR V4 üst sınırı 49.6 dB.")
    if args.her < 1:
        parser.error("--her en az 1 olmalıdır.")
    if args.bekle < CHUNK_DURATION_S:
        parser.error(f"--bekle en az {CHUNK_DURATION_S} sn olmalıdır.")
    if not (0.0 <= args.esik <= 1.0):
        parser.error("--esik 0.0 ile 1.0 arasında olmalıdır.")
    if not np.isfinite(args.min_snr) or args.min_snr < 0.0:
        parser.error("--min-snr 0 veya daha büyük olmalıdır.")
    if args.maks_sinyal < 1:
        parser.error("--maks-sinyal en az 1 olmalıdır.")
    if args.oylama < 1:
        parser.error("--oylama en az 1 olmalıdır.")

    return args, mode, centers_mhz, range_bounds, file_center_hz


def main(argv: Optional[Sequence[str]] = None) -> int:
    args, mode, centers_mhz, range_bounds, file_center_hz = parse_and_validate_args(argv)

    model_path = args.model or resolve_asset("model_v2b.onnx")
    classes_path = args.siniflar or resolve_asset("siniflar.json")

    classifier = OnnxClassifier(model_path, classes_path)
    detector = SignalDetector(SAMPLE_RATE_HZ, DET_NFFT)
    channelizer = TwoStageChannelizer(CHUNK_SAMPLES, SAMPLE_RATE_HZ)
    tracker = SignalTracker(
        centers_mhz=centers_mhz,
        classes=classifier.classes,
        threshold=args.esik,
        vote_windows=args.oylama,
    )

    logger: Optional[DecisionLogger] = DecisionLogger(args.kayit) if args.kayit else None
    queue = ChunkQueue(max_items=QUEUE_MAX_CHUNKS)
    sdr_source: Optional[RtlSdrSource] = None
    file_source: Optional[FileReplaySource] = None
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="tayf-sig")

    stop_requested = False

    def _handle_sig(_signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_sigint = signal.signal(signal.SIGINT, _handle_sig)
    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sig)

    use_ansi_screen = not args.sade
    alt_screen_active = False

    cycle_dt_s = CHUNK_DURATION_S * args.her
    budget_ms = int(round(cycle_dt_s * 1000.0))

    center_idx = 0
    initial_gain = float(args.kazanc)
    current_gain = initial_gain
    gain_warning: Optional[str] = None
    dwell_cycles = 0
    cycles_per_dwell = max(1, int(round(args.bekle / cycle_dt_s)))
    timing_history: List[StepTimings] = []

    def _current_tune_hz() -> float:
        if mode == "DOSYA" and file_center_hz is not None:
            return file_center_hz
        return centers_mhz[center_idx] * 1e6 + TUNE_OFFSET_HZ

    try:
        tracker.begin_dwell(center_idx)

        if mode == "DOSYA":
            file_source = FileReplaySource(queue, args.dosya, realtime=True, every_n=args.her)
            active_gen = file_source.start()
        else:
            sdr_source = RtlSdrSource(queue, every_n=args.her)
            active_gen = sdr_source.start(_current_tune_hz(), current_gain)

        if use_ansi_screen:
            sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")
            sys.stdout.flush()
            alt_screen_active = True

        while not stop_requested:
            item = queue.get(timeout=0.25)
            if item is None:
                continue
            gen, raw_bytes, _read_ts = item
            if gen != active_gen:
                continue
            if raw_bytes is None:
                if sdr_source is not None and sdr_source.last_error:
                    raise RuntimeError(sdr_source.last_error)
                if file_source is not None and file_source.last_error:
                    raise RuntimeError(file_source.last_error)
                break

            t_cycle_0 = time.perf_counter()
            now_dt = datetime.now()
            now_str = now_dt.strftime("%H:%M:%S")
            now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%S")

            # 1. Ham uint8 -> complex64 + kırpılma oranı
            t0 = time.perf_counter()
            iq, clip_frac = cu8_bytes_to_iq_and_clip(raw_bytes)
            t_read_ms = (time.perf_counter() - t0) * 1000.0

            # 2. Hızlı tespit + --min-snr zayıf tespit süzgeci
            tune_hz = _current_tune_hz()
            display_center_hz = centers_mhz[center_idx] * 1e6
            t0 = time.perf_counter()
            detections, weak_count = detector.detect(
                iq,
                tune_hz,
                max_signals=args.maks_sinyal,
                display_center_hz=display_center_hz,
                min_snr_db=args.min_snr,
            )
            t_detect_ms = (time.perf_counter() - t0) * 1000.0

            # 3 & 4. Sinyal başına iki aşamalı kesme + spektrogram + ONNX (ThreadPoolExecutor, max_workers=3)
            t_par_ms = 0.0
            t_chan_ms = 0.0
            t_spec_ms = 0.0
            t_onnx_ms = 0.0
            observations: List[Tuple[float, float, np.ndarray]] = []

            if detections:
                t0 = time.perf_counter()
                if len(detections) == 1:
                    results = [process_single_signal(iq, detections[0], channelizer, classifier)]
                else:
                    futs = [
                        executor.submit(process_single_signal, iq, d, channelizer, classifier)
                        for d in detections
                    ]
                    results = [f.result() for f in futs]
                t_par_ms = (time.perf_counter() - t0) * 1000.0
                for freq_hz, snr_db, probs, c_ms, s_ms, o_ms in results:
                    observations.append((freq_hz, snr_db, probs))
                    t_chan_ms += c_ms
                    t_spec_ms += s_ms
                    t_onnx_ms += o_ms

            # 5. Takip ve oylama
            visible_tracks, updated_tracks, noise_count = tracker.update(
                center_idx=center_idx,
                observations=observations,
                time_str=now_str,
                dt_s=cycle_dt_s,
            )

            center_mhz = centers_mhz[center_idx]
            if logger is not None:
                for tr in updated_tracks:
                    if tr.decision != "gurultu":
                        logger.log_decision(now_iso, center_mhz, tr, current_gain)

            # Kırpılma koruması: parçalar arasında uygulanır (pencere içinde değil)
            gain_dropped_now = False
            if clip_frac > CLIP_THRESHOLD:
                lower = next_lower_v4_gain(current_gain)
                if lower is not None and lower < current_gain:
                    old_g = current_gain
                    current_gain = lower
                    gain_warning = f"Kazanç {old_g:.1f} → {current_gain:.1f} dB'ye düşürüldü (kırpılma)"
                    tracker.add_gain_event(now_str, center_mhz, old_g, current_gain, clip_frac)
                    if logger is not None:
                        logger.log_gain_drop(now_iso, center_mhz, old_g, current_gain, clip_frac)
                    gain_dropped_now = True

            t_total_ms = (time.perf_counter() - t_cycle_0) * 1000.0
            step_t = StepTimings(
                read_ms=t_read_ms,
                detect_ms=t_detect_ms,
                parallel_ms=t_par_ms,
                chan_ms=t_chan_ms,
                spec_ms=t_spec_ms,
                onnx_ms=t_onnx_ms,
                total_ms=t_total_ms,
                n_signals=len(detections),
                weak_count=weak_count,
            )
            timing_history.append(step_t)

            dwell_cycles += 1
            dwell_elapsed_s = dwell_cycles * cycle_dt_s

            if use_ansi_screen:
                frame = render_screen(
                    mode=mode,
                    centers_mhz=centers_mhz,
                    center_idx=center_idx,
                    range_bounds=range_bounds,
                    gain_db=current_gain,
                    dwell_elapsed_s=dwell_elapsed_s,
                    dwell_total_s=args.bekle,
                    cycle_ms=t_total_ms,
                    budget_ms=budget_ms,
                    dropped_chunks=queue.dropped_chunks,
                    noise_count=noise_count,
                    weak_count=weak_count,
                    model_label=classifier.model_label,
                    visible_tracks=visible_tracks,
                    center_clock_s=tracker.centers[center_idx].clock_s,
                    cycle_dt_s=cycle_dt_s,
                    recent_events=tracker.recent_events,
                    tracker=tracker,
                    gain_warning=gain_warning,
                    timings=step_t if args.olcum else None,
                    now_str=now_str,
                )
                sys.stdout.write(frame)
                sys.stdout.flush()
            else:
                print_plain_lines(
                    now_str=now_str,
                    center_mhz=center_mhz,
                    updated_tracks=updated_tracks,
                    gain_warning=gain_warning if gain_dropped_now else None,
                    timings=step_t if args.olcum else None,
                )

            switched_center = False
            if mode in ("LİSTE", "ARALIK") and len(centers_mhz) > 1 and dwell_cycles >= cycles_per_dwell:
                tracker.end_dwell(center_idx)
                center_idx = (center_idx + 1) % len(centers_mhz)
                dwell_cycles = 0
                current_gain = initial_gain
                gain_warning = None
                tracker.begin_dwell(center_idx)
                switched_center = True

            if sdr_source is not None and not stop_requested and (switched_center or gain_dropped_now):
                active_gen = sdr_source.start(_current_tune_hz(), current_gain)

    except RuntimeError as exc:
        if alt_screen_active:
            sys.stdout.write("\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
            alt_screen_active = False
        print(f"HATA: {exc}", file=sys.stderr)
        return 1
    finally:
        if sdr_source is not None:
            sdr_source.stop()
        if file_source is not None:
            file_source.stop()
        executor.shutdown(wait=True)
        if logger is not None:
            logger.close()
        if alt_screen_active:
            sys.stdout.write("\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)

    if args.olcum:
        print_timing_summary(timing_history, queue.dropped_chunks)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
