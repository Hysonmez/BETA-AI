"""Saf NumPy tabanlı ICM-20948 ivmeölçer ön uç modülü.

T3-GEM-O1 kartı üzerinde `scipy` bağımlılığı olmadan eğitim hattındaki
5 Hz Butterworth HPF + 3B rotasyon-değişmez büyüklük + Log-STFT + PCEN + Delta
özellik çıkarımını birebir uygular.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_FS: int = 225
WINDOW_SEC: float = 2.0
HOP_SEC: float = 0.25
HPF_CUTOFF_HZ: float = 5.0
N_FFT: int = 64
HOP_LENGTH: int = 14
TARGET_FREQ_BINS: int = 32
TARGET_TIME_FRAMES: int = 32

DEFAULT_NORM_STATS: Dict[str, Tuple[float, float]] = {
    "log_stft": (-14.0, 0.0),
    "pcen": (0.0, 4.0),
    "delta": (-6.0, 6.0),
}


@lru_cache(maxsize=16)
def _butter_highpass_sos(order: int = 4, cutoff: float = HPF_CUTOFF_HZ, fs: float = float(DEFAULT_FS)) -> np.ndarray:
    """Saf NumPy ile 4. derece (veya çift derece) Butterworth HPF için SOS katsayıları üretir."""
    n = int(order)
    if n <= 0 or n % 2 != 0:
        raise ValueError(f"Desteklenen HPF derecesi pozitif çift tam sayı olmalıdır: {n}")

    # Analog Butterworth prototip kutupları (sol yarı düzlem)
    m = np.arange(-n + 1, n, 2, dtype=np.float64)
    p_lp = -np.exp(1j * np.pi * m / (2.0 * n))

    # Ön büküm (prewarp) + analog LP -> HP dönüşümü (s -> wn / s)
    warped = 2.0 * float(fs) * np.tan(np.pi * float(cutoff) / float(fs))
    p_hp = warped / p_lp
    z_hp = np.zeros(n, dtype=np.complex128)
    # HPF sürekli kazancı = 1.0; bilineer dönüşüm kazancı:
    fs2 = 2.0 * float(fs)
    z_d = (fs2 + z_hp) / (fs2 - z_hp)  # z = 1 (n adet sıfır)
    p_d = (fs2 + p_hp) / (fs2 - p_hp)
    k_d = float(np.real(np.prod(fs2 - z_hp) / np.prod(fs2 - p_hp)))

    # Eşlenik çiftleri imajiner kısma göre sıralayıp 2. derece kesitlere (SOS) ayır
    p_sorted = sorted(p_d, key=lambda c: (round(float(np.real(c)), 12), -abs(float(np.imag(c)))))
    # Eşlenik çiftleri grupla: üst yarı ve alt yarıdan al
    upper = [c for c in p_d if np.imag(c) > 1e-12]
    reals = [c for c in p_d if abs(np.imag(c)) <= 1e-12]
    upper.sort(key=lambda c: abs(c), reverse=True)

    pairs: List[Tuple[complex, complex]] = []
    for u in upper:
        pairs.append((u, np.conj(u)))
    for i in range(0, len(reals), 2):
        pairs.append((reals[i], reals[i + 1]))

    n_sec = n // 2
    sos = np.zeros((n_sec, 6), dtype=np.float64)
    # Her HPF biquad'ı (1 - z^-1)^2 payına sahiptir; toplam kazancı ilk kesite uygula
    for idx, (p1, p2) in enumerate(pairs):
        a = np.real(np.poly([p1, p2]))
        b = np.array([1.0, -2.0, 1.0], dtype=np.float64)
        if idx == 0:
            b = b * k_d
        sos[idx, :3] = b
        sos[idx, 3:] = a
    return sos


def _biquad_zi(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Direct Form II Transposed tek kesit için steady-state başlangıç durumu (zi)."""
    # a[0] = 1 kabul edilir
    mat = np.array(
        [
            [1.0 + a[1], -1.0],
            [a[2], 1.0],
        ],
        dtype=np.float64,
    )
    rhs = np.array(
        [
            b[1] - a[1] * b[0],
            b[2] - a[2] * b[0],
        ],
        dtype=np.float64,
    )
    return np.linalg.solve(mat, rhs)


def _sosfilt_1d(sos: np.ndarray, x: np.ndarray, zi: Optional[np.ndarray] = None) -> np.ndarray:
    """Tek boyutlu sinyal üzerinde saf NumPy Direct Form II Transposed SOS süzgeci."""
    y = x.astype(np.float64, copy=True)
    n_sec = sos.shape[0]
    n_samples = y.shape[0]
    for s in range(n_sec):
        b0, b1, b2, _a0, a1, a2 = sos[s]
        z0 = float(zi[s, 0]) if zi is not None else 0.0
        z1 = float(zi[s, 1]) if zi is not None else 0.0
        out = np.empty(n_samples, dtype=np.float64)
        for i in range(n_samples):
            xi = y[i]
            yi = b0 * xi + z0
            z0 = b1 * xi - a1 * yi + z1
            z1 = b2 * xi - a2 * yi
            out[i] = yi
        y = out
    return y


def _sosfilt_zi(sos: np.ndarray) -> np.ndarray:
    """Kaskat SOS süzgeci için steady-state başlangıç durumu."""
    n_sec = sos.shape[0]
    zi = np.zeros((n_sec, 2), dtype=np.float64)
    scale = 1.0
    for s in range(n_sec):
        b = sos[s, :3]
        a = sos[s, 3:]
        zi[s] = scale * _biquad_zi(b, a)
        denom = float(np.sum(a))
        dc_gain = float(np.sum(b)) / denom if abs(denom) > 1e-15 else 0.0
        scale *= dc_gain
    return zi


@lru_cache(maxsize=16)
def _butter_hp_impulse(order: int, cutoff: float, fs: float) -> np.ndarray:
    """Butterworth HPF için dürtü yanıtını bir kez hesaplayıp önbellekte tutar."""
    sos = _butter_highpass_sos(order=order, cutoff=cutoff, fs=fs)
    imp_len = min(2048, max(256, int(round(6.0 * float(fs) / max(float(cutoff), 0.5)))))
    imp = np.zeros(imp_len, dtype=np.float64)
    imp[0] = 1.0
    return _sosfilt_1d(sos, imp)


@lru_cache(maxsize=32)
def _butter_hp_fft(order: int, cutoff: float, fs: float, n_fft: int) -> np.ndarray:
    """Önceden hesaplanmış HPF dürtü yanıtının RFFT spektrumunu döndürür."""
    h = _butter_hp_impulse(order=order, cutoff=cutoff, fs=fs)
    return np.fft.rfft(h, n=int(n_fft))[:, None]


def _sosfiltfilt_fast(order: int, cutoff: float, fs: float, arr: np.ndarray) -> np.ndarray:
    """SciPy `sosfiltfilt` ile birebir eşdeğer, vektörize RFFT sıfır fazlı SOS süzgeci."""
    sos = _butter_highpass_sos(order=order, cutoff=cutoff, fs=fs)
    h = _butter_hp_impulse(order=order, cutoff=cutoff, fs=fs)
    n_samples, _ = arr.shape
    n_sec = sos.shape[0]
    edge = min(3 * (2 * n_sec + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))), n_samples - 1)

    if edge > 0:
        left = 2.0 * arr[0:1] - arr[edge:0:-1]
        right = 2.0 * arr[-1:] - arr[-2 : -edge - 2 : -1]
        ext = np.vstack([left, arr, right])
    else:
        ext = arr

    imp_len = h.shape[0]
    ext_len = ext.shape[0]
    n_fft = 1 << int(np.ceil(np.log2(ext_len + 2 * imp_len)))
    h_spec = _butter_hp_fft(order=order, cutoff=cutoff, fs=fs, n_fft=n_fft)

    ext_f = np.vstack([np.repeat(ext[0:1], imp_len, axis=0), ext])
    fwd = np.fft.irfft(np.fft.rfft(ext_f, n=n_fft, axis=0) * h_spec, n=n_fft, axis=0)[imp_len : imp_len + ext_len]

    fwd_r = fwd[::-1]
    ext_b = np.vstack([np.repeat(fwd_r[0:1], imp_len, axis=0), fwd_r])
    rev = np.fft.irfft(np.fft.rfft(ext_b, n=n_fft, axis=0) * h_spec, n=n_fft, axis=0)[imp_len : imp_len + ext_len][::-1]
    return rev[edge : edge + n_samples] if edge > 0 else rev


def _sosfiltfilt(sos: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """SciPy `sosfiltfilt` ile eşdeğer ileri-geri sıfır fazlı SOS süzgeci (axis=0)."""
    n_samples, n_ch = arr.shape
    n_sec = sos.shape[0]
    edge = 3 * (2 * n_sec + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum())))
    if n_samples <= edge:
        edge = max(0, n_samples - 1)

    zi_base = _sosfilt_zi(sos)
    out = np.empty_like(arr, dtype=np.float64)
    for c in range(n_ch):
        col = arr[:, c].astype(np.float64, copy=False)
        if edge > 0:
            left = 2.0 * col[0] - col[edge:0:-1]
            right = 2.0 * col[-1] - col[-2 : -edge - 2 : -1]
            ext = np.concatenate([left, col, right])
        else:
            ext = col
        fwd = _sosfilt_1d(sos, ext, zi=zi_base * ext[0])
        rev = _sosfilt_1d(sos, fwd[::-1], zi=zi_base * fwd[-1])[::-1]
        out[:, c] = rev[edge : edge + n_samples] if edge > 0 else rev
    return out


def resample_to_target(accel_xyz: np.ndarray, orig_fs: int, target_fs: int = DEFAULT_FS) -> np.ndarray:
    """Saf NumPy doğrusal enterpolasyon (düşük örneklemede anti-aliasing penceresi ile)."""
    arr = np.asarray(accel_xyz, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    if orig_fs <= 0 or orig_fs == target_fs or arr.shape[0] < 4:
        return arr

    # Downsampling sırasında basit anti-aliasing hareketli ortalama uygula
    work = arr.astype(np.float64)
    if orig_fs > target_fs * 1.5:
        ratio = int(round(orig_fs / float(target_fs)))
        if ratio >= 2:
            k = np.hanning(ratio * 2 + 1)
            k /= np.sum(k)
            pad = ratio
            padded = np.pad(work, ((pad, pad), (0, 0)), mode="edge")
            smoothed = np.empty_like(work)
            for c in range(work.shape[1]):
                smoothed[:, c] = np.convolve(padded[:, c], k, mode="valid")[: work.shape[0]]
            work = smoothed

    n_in = work.shape[0]
    n_out = max(1, int(round(n_in * float(target_fs) / float(orig_fs))))
    x_old = np.arange(n_in, dtype=np.float64)
    x_new = np.linspace(0.0, float(n_in - 1), n_out, dtype=np.float64)
    out = np.empty((n_out, work.shape[1]), dtype=np.float32)
    for c in range(work.shape[1]):
        out[:, c] = np.interp(x_new, x_old, work[:, c]).astype(np.float32)
    return out


def highpass_filter(
    accel_xyz: np.ndarray,
    fs: int = DEFAULT_FS,
    cutoff: float = HPF_CUTOFF_HZ,
    order: int = 4,
) -> np.ndarray:
    """4. derece Butterworth yüksek geçiren filtreyle yerçekimi (DC) bileşenini atar."""
    arr = np.asarray(accel_xyz, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] < 4 or cutoff <= 0.0 or cutoff >= 0.49 * fs:
        return arr.astype(np.float32)

    sos = _butter_highpass_sos(order=int(order), cutoff=float(cutoff), fs=float(fs))
    padlen = 3 * (2 * sos.shape[0] + 1)
    if arr.shape[0] > max(padlen, 32):
        filtered = _sosfiltfilt_fast(order=int(order), cutoff=float(cutoff), fs=float(fs), arr=arr)
    else:
        filtered = np.empty_like(arr, dtype=np.float64)
        shifted = arr - arr[:1]
        for c in range(arr.shape[1]):
            filtered[:, c] = _sosfilt_1d(sos, shifted[:, c])
    return np.nan_to_num(filtered, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def compute_magnitude(accel_xyz_hp: np.ndarray) -> np.ndarray:
    """3B eksenlerden dönme-değişmez (rotation-invariant) toplam ivme büyüklüğünü hesaplar."""
    arr = np.asarray(accel_xyz_hp, dtype=np.float64)
    if arr.ndim == 1:
        return np.abs(arr).astype(np.float32)
    return np.sqrt(np.sum(arr * arr, axis=-1)).astype(np.float32)


def compute_pcen(
    mag_spec: np.ndarray,
    s: float = 0.15,
    alpha: float = 0.8,
    delta: float = 2.0,
    r: float = 0.5,
    eps: float = 1e-6,
) -> np.ndarray:
    """Durağan makine/jeneratör titreşimini bastıran saf NumPy PCEN uygular."""
    e_arr = np.maximum(np.asarray(mag_spec, dtype=np.float64), 0.0)
    if e_arr.shape[1] == 0:
        return e_arr.astype(np.float32)

    m_arr = np.empty_like(e_arr)
    m_arr[:, 0] = e_arr[:, 0]
    one_minus_s = 1.0 - s
    for t in range(1, e_arr.shape[1]):
        m_arr[:, t] = one_minus_s * m_arr[:, t - 1] + s * e_arr[:, t]

    smooth = np.power(eps + m_arr, alpha)
    pcen = np.power(e_arr / smooth + delta, r) - np.power(delta, r)
    return np.nan_to_num(pcen, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _pad_or_crop_1d(sig: np.ndarray, target_len: int) -> np.ndarray:
    n = sig.shape[0]
    if n == target_len:
        return sig
    if n < target_len:
        out = np.zeros(target_len, dtype=sig.dtype)
        out[:n] = sig
        return out
    return sig[-target_len:]


def _pad_or_crop_2d(
    spec: np.ndarray,
    freq_bins: int = TARGET_FREQ_BINS,
    time_frames: int = TARGET_TIME_FRAMES,
) -> np.ndarray:
    f, t = spec.shape
    out = np.zeros((freq_bins, time_frames), dtype=spec.dtype)
    f_use = min(f, freq_bins)
    t_use = min(t, time_frames)
    out[:f_use, :t_use] = spec[:f_use, :t_use]
    return out


def _stft_mag(sig: np.ndarray, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH) -> np.ndarray:
    """SciPy `stft(..., window='hann', boundary='zeros', padded=True)` ile eşdeğer saf NumPy STFT."""
    half = n_fft // 2
    x = np.pad(np.asarray(sig, dtype=np.float64), (half, half), mode="constant")
    rem = (x.shape[0] - n_fft) % hop_length
    if rem != 0:
        x = np.pad(x, (0, hop_length - rem), mode="constant")

    n_frames = 1 + (x.shape[0] - n_fft) // hop_length
    idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * hop_length
    # SciPy stft varsayılan periyodik Hann penceresi + spectrum ölçeklemesi (1 / sum(win))
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / float(n_fft))
    scale = 1.0 / float(np.sum(win))
    frames = x[idx] * win[None, :]
    zxx = np.fft.rfft(frames, n=n_fft, axis=1).T * scale
    return np.abs(zxx[1:, :]).astype(np.float32)  # DC bin (0) atılır -> 32 bant


def _normalize_channels(
    channels: np.ndarray,
    norm_stats: Optional[Dict[str, Tuple[float, float]]] = None,
    mode: str = "full",
) -> np.ndarray:
    stats = norm_stats or DEFAULT_NORM_STATS
    keys = ("log_stft", "pcen", "delta") if mode == "full" else ("log_stft", "log_stft", "log_stft")

    out = np.empty_like(channels, dtype=np.float32)
    for idx, key in enumerate(keys):
        vmin, vmax = stats.get(key, DEFAULT_NORM_STATS[key])
        denom = max(float(vmax) - float(vmin), 1e-6)
        scaled = (channels[idx].astype(np.float32) - float(vmin)) / denom
        out[idx] = np.clip(scaled, 0.0, 1.0)
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)


def extract_features(
    accel_xyz: np.ndarray,
    fs: int = DEFAULT_FS,
    mode: str = "full",
    norm_stats: Optional[Dict[str, Tuple[float, float]]] = None,
    target_fs: int = DEFAULT_FS,
    window_sec: float = WINDOW_SEC,
) -> np.ndarray:
    """(N, 3) ham ivmeölçer verisinden TIDL uyumlu (3, 32, 32) float32 tensör üretir."""
    if mode not in ("full", "log_stft"):
        raise ValueError(f"Desteklenmeyen ön uç modu: {mode}")

    arr = np.asarray(accel_xyz, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"accel_xyz şekli (N, 3) olmalıdır, alınan: {arr.shape}")

    if fs != target_fs:
        arr = resample_to_target(arr, orig_fs=fs, target_fs=target_fs)
        fs_eff = target_fs
    else:
        fs_eff = fs

    target_samples = int(round(fs_eff * window_sec))
    if arr.shape[0] < target_samples:
        padded = np.zeros((target_samples, 3), dtype=np.float32)
        padded[: arr.shape[0]] = arr
        arr = padded
    elif arr.shape[0] > target_samples:
        start = (arr.shape[0] - target_samples) // 2
        arr = arr[start : start + target_samples]

    hp = highpass_filter(arr, fs=fs_eff, cutoff=HPF_CUTOFF_HZ, order=4)
    mag = compute_magnitude(hp)
    mag = _pad_or_crop_1d(mag, target_samples)

    mag_spec = _stft_mag(mag, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag_spec = _pad_or_crop_2d(mag_spec, TARGET_FREQ_BINS, TARGET_TIME_FRAMES)

    log_stft = np.log(mag_spec + 1e-6).astype(np.float32)
    if mode == "full":
        pcen = compute_pcen(mag_spec)
        delta = np.diff(log_stft, axis=1, prepend=log_stft[:, :1]).astype(np.float32)
        stacked = np.stack([log_stft, pcen, delta], axis=0)
    else:
        stacked = np.stack([log_stft, log_stft, log_stft], axis=0)

    return _normalize_channels(stacked, norm_stats=norm_stats, mode=mode)


def build_frontend_config(
    mode: str = "full",
    fs: int = DEFAULT_FS,
    norm_stats: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    stats = norm_stats or DEFAULT_NORM_STATS
    return {
        "fs": int(fs),
        "window_sec": float(WINDOW_SEC),
        "hop_sec": float(HOP_SEC),
        "hpf_cutoff_hz": float(HPF_CUTOFF_HZ),
        "n_fft": int(N_FFT),
        "hop_length": int(HOP_LENGTH),
        "input_shape": [1, 3, TARGET_FREQ_BINS, TARGET_TIME_FRAMES],
        "mode": mode,
        "norm_stats": {k: [float(v[0]), float(v[1])] for k, v in stats.items()},
    }


def save_frontend_config(path: str | Path, cfg: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def load_frontend_config(path: str | Path) -> Dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if "norm_stats" in cfg:
        cfg["norm_stats"] = {k: (float(v[0]), float(v[1])) for k, v in cfg["norm_stats"].items()}
    return cfg
