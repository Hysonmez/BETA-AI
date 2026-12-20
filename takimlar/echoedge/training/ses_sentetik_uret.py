"""Gerçek ses kayıtlarından konuşmacı-anonimleştirilmiş ve enkaz akustikli veri çoğaltma betiği.

`.m4a`, `.mp3`, `.aac` veya `.wav` biçimindeki ham yardım çağrılarını `16 kHz`
mono `.wav` biçimine dönüştürür; Tepe-Kilitli Faz Vokoderi (Laroche & Dolson)
ve Bilineer Kepstral Formant Bükme ile kaynak konuşmacının kimliğini tamamen
değiştirerek 6 farklı gerçekçi insan karakteri (`PERSONALAR`) ve 9 fiziksel
enkaz/ortam profili üretir.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import glob
import os
import shutil
import struct
import subprocess
import uuid
import wave
from math import gcd
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.signal import butter, fftconvolve, istft, resample_poly, sosfiltfilt, stft

SR: int = 16000
ORTAMLAR: Tuple[str, ...] = (
    "temiz_yakin",
    "temiz_mesafe",
    "hafif_oda_yanki",
    "enkaz_boguk_temiz",
    "uzak_kisik_temiz",
    "hafif_ortam_snr",
    "mikrofon_karakter",
)
PERSONALAR: Tuple[str, ...] = (
    "kisi_kalin_erkek",
    "kisi_bariton_erkek",
    "kisi_genc_tenor",
    "kisi_alto_kadin",
    "kisi_parlak_kadin",
    "kisi_yorgun_yasli",
)


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, s: str) -> "_GUID":
        b = uuid.UUID(s).bytes_le
        d1, d2, d3 = struct.unpack("<IHH", b[:8])
        return cls(d1, d2, d3, (ctypes.c_ubyte * 8)(*b[8:]))


def _com_call(obj: ctypes.c_void_p, idx: int, restype: object, *args_with_types: Tuple[object, object]) -> object:
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    fn = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *[t for t, _ in args_with_types])(vtbl[idx])
    return fn(obj, *[v for _, v in args_with_types])


def _decode_windows_mf(yol: Path) -> Tuple[np.ndarray, int]:
    """Windows Media Foundation SourceReader ile .m4a/.mp3/.aac dosyasını PCM float32 çözer."""
    ole32 = ctypes.WinDLL("ole32")
    mfplat = ctypes.WinDLL("mfplat")
    mfrw = ctypes.WinDLL("mfreadwrite")

    mf_major = _GUID.from_str("48eba18e-f8c9-4687-bf11-0a74c9f96a8f")
    mf_sub = _GUID.from_str("f7e34c9a-42e8-4714-b74b-cb29d72c35e5")
    mf_audio = _GUID.from_str("73647561-0000-0010-8000-00aa00389b71")
    mf_pcm = _GUID.from_str("00000001-0000-0010-8000-00aa00389b71")
    mf_ch = _GUID.from_str("37e48bf5-645e-4c5b-89de-ada9e29b696a")
    mf_sr = _GUID.from_str("5faeeae7-0290-4c31-9e8a-c534f68d9dba")
    mf_bits = _GUID.from_str("f2deb57f-40fa-4764-aa33-ed4f2d1ff669")
    first_audio = 0xFFFFFFFD

    ole32.CoInitializeEx(None, 2)
    if mfplat.MFStartup(0x00020070, 0) != 0:
        raise RuntimeError("Media Foundation başlatılamadı.")

    reader = ctypes.c_void_p()
    mt = ctypes.c_void_p()
    cur_mt = ctypes.c_void_p()
    try:
        hr = mfrw.MFCreateSourceReaderFromURL(ctypes.c_wchar_p(str(yol)), None, ctypes.byref(reader))
        if hr != 0:
            raise RuntimeError(f"Ses dosyası açılamadı ({hex(hr & 0xFFFFFFFF)}): {yol}")

        mfplat.MFCreateMediaType(ctypes.byref(mt))
        _com_call(mt, 24, ctypes.c_long, (ctypes.POINTER(_GUID), ctypes.byref(mf_major)), (ctypes.POINTER(_GUID), ctypes.byref(mf_audio)))
        _com_call(mt, 24, ctypes.c_long, (ctypes.POINTER(_GUID), ctypes.byref(mf_sub)), (ctypes.POINTER(_GUID), ctypes.byref(mf_pcm)))
        _com_call(mt, 21, ctypes.c_long, (ctypes.POINTER(_GUID), ctypes.byref(mf_bits)), (ctypes.c_uint32, 16))
        if _com_call(reader, 7, ctypes.c_long, (ctypes.c_uint32, first_audio), (ctypes.c_void_p, None), (ctypes.c_void_p, mt)) != 0:
            raise RuntimeError(f"PCM dönüşüm biçimi ayarlanamadı: {yol}")

        _com_call(reader, 6, ctypes.c_long, (ctypes.c_uint32, first_audio), (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(cur_mt)))
        sr = ctypes.c_uint32()
        ch = ctypes.c_uint32()
        _com_call(cur_mt, 7, ctypes.c_long, (ctypes.POINTER(_GUID), ctypes.byref(mf_sr)), (ctypes.POINTER(ctypes.c_uint32), ctypes.byref(sr)))
        _com_call(cur_mt, 7, ctypes.c_long, (ctypes.POINTER(_GUID), ctypes.byref(mf_ch)), (ctypes.POINTER(ctypes.c_uint32), ctypes.byref(ch)))

        chunks: List[bytes] = []
        while True:
            actual, flags, ts, sample = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_int64(), ctypes.c_void_p()
            hr = _com_call(
                reader,
                9,
                ctypes.c_long,
                (ctypes.c_uint32, first_audio),
                (ctypes.c_uint32, 0),
                (ctypes.POINTER(ctypes.c_uint32), ctypes.byref(actual)),
                (ctypes.POINTER(ctypes.c_uint32), ctypes.byref(flags)),
                (ctypes.POINTER(ctypes.c_int64), ctypes.byref(ts)),
                (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(sample)),
            )
            if hr != 0 or (flags.value & 2):
                break
            if sample.value:
                buf = ctypes.c_void_p()
                _com_call(sample, 41, ctypes.c_long, (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(buf)))
                ptr, maxlen, curlen = ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_uint32()
                _com_call(
                    buf,
                    3,
                    ctypes.c_long,
                    (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(ptr)),
                    (ctypes.POINTER(ctypes.c_uint32), ctypes.byref(maxlen)),
                    (ctypes.POINTER(ctypes.c_uint32), ctypes.byref(curlen)),
                )
                chunks.append(ctypes.string_at(ptr.value, curlen.value))
                _com_call(buf, 4, ctypes.c_long)
                _com_call(buf, 2, ctypes.c_ulong)
                _com_call(sample, 2, ctypes.c_ulong)

        pcm = np.frombuffer(b"".join(chunks), dtype=np.int16).astype(np.float32) / 32768.0
        if ch.value > 1:
            pcm = pcm.reshape(-1, int(ch.value)).mean(axis=1)
        return pcm.astype(np.float32), int(sr.value)
    finally:
        for obj in (cur_mt, mt, reader):
            if obj.value:
                _com_call(obj, 2, ctypes.c_ulong)
        mfplat.MFShutdown()


def _wav_oku(yol: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(yol), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Desteklenmeyen WAV genişliği ({sw} bayt): {yol}")
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr.astype(np.float32), int(sr)


def ses_oku_16k(yol: str | Path) -> np.ndarray:
    """Herhangi bir ses dosyasını (WAV/M4A/MP3) 16 kHz mono float32 olarak okur."""
    p = Path(yol)
    if p.suffix.lower() == ".wav":
        arr, sr = _wav_oku(p)
    elif os.name == "nt":
        arr, sr = _decode_windows_mf(p)
    else:
        ff = shutil.which("ffmpeg")
        if ff is None:
            raise RuntimeError(f"WAV dışı dosya için ffmpeg gerekli: {p}")
        res = subprocess.run(
            [ff, "-v", "error", "-i", str(p), "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1"],
            capture_output=True,
            check=True,
        )
        return (np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0).astype(np.float32)

    if sr != SR and len(arr) > 4:
        g = gcd(SR, sr)
        arr = resample_poly(arr.astype(np.float64), up=SR // g, down=sr // g).astype(np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def wav_kaydet_16k(yol: str | Path, ses: np.ndarray, sr: int = SR) -> None:
    p = Path(yol)
    p.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(ses, dtype=np.float32), -0.98, 0.98)
    pcm = np.clip(clipped * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())


def estimate_f0(x: np.ndarray, sr: int = SR) -> float:
    """Sesli çerçevelerde otokorelasyon medyanıyla kaynak temel frekansını (F0 Hz) tahmin eder."""
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) < 1024:
        return 160.0
    sos = butter(3, [65.0, 420.0], btype="bandpass", fs=float(sr), output="sos")
    xf = sosfiltfilt(sos, arr)
    win, hop = 640, 160
    lag_min = max(1, int(round(sr / 400.0)))
    lag_max = min(win - 2, int(round(sr / 65.0)))
    e_max = max(float(np.max(xf * xf)), 1e-9)
    f0s: List[float] = []
    for st in range(0, len(xf) - win + 1, hop):
        fr = xf[st : st + win]
        if float(np.mean(fr * fr)) < 0.03 * e_max:
            continue
        fr = fr - np.mean(fr)
        ac = np.correlate(fr, fr, mode="full")[win - 1 :]
        if ac[0] <= 1e-10:
            continue
        ac = ac / ac[0]
        seg = ac[lag_min : lag_max + 1]
        best = int(np.argmax(seg))
        if seg[best] > 0.42:
            f0s.append(float(sr) / float(lag_min + best))
    return float(np.median(f0s)) if f0s else 160.0


def gurultu_sonumle(x: np.ndarray, sr: int = SR, strength: float = 1.0) -> np.ndarray:
    """85 Hz HPF + karar-yönlendirmeli Wiener sönümleme + yumuşak VAD arka-plan kapısı."""
    arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=1.0, neginf=-1.0)
    if len(arr) < 1024:
        return arr.astype(np.float32)

    # 1) 4. derece 85 Hz Butterworth yüksek geçiren filtre (DC ve alt uğultu temizliği)
    sos_hp = butter(4, 85.0, btype="highpass", fs=float(sr), output="sos")
    xf = sosfiltfilt(sos_hp, arr)

    # 2) Karar-yönlendirmeli STFT Spektral Wiener sönümleyici
    n_fft, hop = 1024, 128
    _, _, z = stft(xf, nperseg=n_fft, noverlap=n_fft - hop, window="hann", boundary="zeros", padded=True)
    mag = np.abs(z)
    pwr = mag * mag
    ang = np.angle(z)

    frame_pwr = np.mean(pwr, axis=0)
    k_quiet = max(2, int(np.ceil(0.15 * len(frame_pwr))))
    quiet_idx = np.argsort(frame_pwr)[:k_quiet]
    noise_psd = np.maximum(np.median(pwr[:, quiet_idx], axis=1, keepdims=True), 1e-12)

    alpha = 1.45 * float(strength)
    beta = 0.07
    gain = np.ones_like(pwr)
    g_prev = np.clip(1.0 - alpha * noise_psd[:, 0] / (pwr[:, 0] + 1e-10), beta, 1.0)
    gain[:, 0] = g_prev
    for t in range(1, pwr.shape[1]):
        snr_post = pwr[:, t] / (noise_psd[:, 0] + 1e-10)
        g_inst = np.clip(1.0 - alpha / (snr_post + 1e-10), beta, 1.0)
        g_prev = 0.82 * g_prev + 0.18 * g_inst
        gain[:, t] = g_prev

    # Müzikal gürültüyü önlemek için frekans ekseninde 3-bin yumuşatma
    if gain.shape[0] >= 3:
        g_pad = np.pad(gain, ((1, 1), (0, 0)), mode="edge")
        gain = 0.25 * g_pad[:-2] + 0.50 * g_pad[1:-1] + 0.25 * g_pad[2:]

    _, y_wiener = istft(mag * gain * np.exp(1j * ang), nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    y = np.nan_to_num(y_wiener[: len(arr)], nan=0.0, posinf=1.0, neginf=-1.0)

    # 3) Konuşma-odaklı yumuşak VAD kapısı (20 ms çerçeve, 60 ms raised-cosine geçiş)
    fr_len = max(1, int(round(0.020 * sr)))  # 20 ms = 320 örnek
    n_fr = len(y) // fr_len
    if n_fr >= 6:
        frames = y[: n_fr * fr_len].reshape(n_fr, fr_len)
        fr_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        bg_floor = float(np.percentile(fr_rms, 15))
        sp_peak = float(np.percentile(fr_rms, 95))
        thresh = max(bg_floor * 2.1, 0.11 * sp_peak)

        active = fr_rms >= thresh
        # Kelime sonları ve nefes/ünsüz geçişlerini korumak için +/- 80 ms (4 çerçeve) genişlet
        hang = 4
        dilated = active.copy()
        for off in range(1, hang + 1):
            dilated[off:] |= active[:-off]
            dilated[:-off] |= active[off:]

        env_fr = np.where(dilated, 1.0, 0.16)
        env = np.repeat(env_fr, fr_len)
        if len(env) < len(y):
            env = np.pad(env, (0, len(y) - len(env)), mode="edge")
        else:
            env = env[: len(y)]

        # 60 ms raised-cosine yumuşatma çekirdeği
        k_len = max(3, int(round(0.060 * sr)) | 1)
        hann_k = np.hanning(k_len)
        hann_k /= np.sum(hann_k)
        env = np.convolve(np.pad(env, (k_len // 2, k_len // 2), mode="edge"), hann_k, mode="valid")[: len(y)]
        y = y * env

    return np.clip(y, -0.98, 0.98).astype(np.float32)


def _phase_vocoder_locked(x: np.ndarray, rate: float, n_fft: int = 2048, hop: int = 128) -> np.ndarray:
    """Laroche & Dolson tepe-kilitli faz vokoderiyle pürüzsüz zaman esnetme."""
    if abs(rate - 1.0) < 0.01 or len(x) < n_fft:
        return x.astype(np.float32, copy=True)

    _, _, z = stft(x.astype(np.float64), nperseg=n_fft, noverlap=n_fft - hop, window="hann", boundary="zeros", padded=True)
    n_bins, n_frames = z.shape
    t_steps = np.arange(0.0, max(1.0, float(n_frames - 1)), float(rate))
    omega = 2.0 * np.pi * hop * np.arange(n_bins, dtype=np.float64) / float(n_fft)
    mag = np.abs(z)
    ang = np.angle(z)

    out = np.zeros((n_bins, len(t_steps)), dtype=np.complex128)
    phase_acc = ang[:, 0].copy()
    idx_bins = np.arange(n_bins)

    for i, t in enumerate(t_steps):
        k = min(int(np.floor(t)), n_frames - 2)
        frac = t - k
        m = (1.0 - frac) * mag[:, k] + frac * mag[:, k + 1]
        if i == 0:
            out[:, i] = m * np.exp(1j * phase_acc)
            continue
        dphi = ang[:, k + 1] - ang[:, k] - omega
        dphi = dphi - 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
        true_freq = omega + dphi

        peaks = np.where((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:]))[0] + 1
        if len(peaks) > 0:
            phase_acc[peaks] = phase_acc[peaks] + true_freq[peaks]
            pos = np.searchsorted(peaks, idx_bins)
            right = np.minimum(pos, len(peaks) - 1)
            left = np.maximum(pos - 1, 0)
            nearest = np.where((idx_bins - peaks[left]) <= (peaks[right] - idx_bins), peaks[left], peaks[right])
            rot = phase_acc[nearest] - ang[nearest, k + 1]
            phase_acc = ang[:, k + 1] + rot
        else:
            phase_acc = phase_acc + true_freq
        out[:, i] = m * np.exp(1j * phase_acc)

    _, y = istft(out, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    return np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def _cepstral_formant_warp(
    x: np.ndarray,
    alpha: float,
    tilt_db: float = 0.0,
    n_fft: int = 1024,
    hop: int = 128,
    lifter: int = 28,
    sr: int = SR,
) -> np.ndarray:
    """Bilineer All-Pass kepstral formant bükme + 2-bantlı doğal ses tınısı EQ."""
    if abs(alpha) < 0.005 and abs(tilt_db) < 0.05:
        return x.astype(np.float32, copy=True)

    _, _, z = stft(x.astype(np.float64), nperseg=n_fft, noverlap=n_fft - hop, window="hann", boundary="zeros", padded=True)
    mag = np.abs(z)
    ang = np.angle(z)
    log_mag = np.log(mag + 1e-7)

    ceps = np.fft.irfft(log_mag, n=n_fft, axis=0)
    win_q = np.zeros(n_fft, dtype=np.float64)
    win_q[0] = 1.0
    q = np.arange(1, lifter + 1)
    taper = 0.5 * (1.0 + np.cos(np.pi * q / float(lifter + 1)))
    win_q[q] = taper
    win_q[n_fft - q] = taper

    env = np.real(np.fft.rfft(ceps * win_q[:, None], n=n_fft, axis=0))
    exc = log_mag - env

    n_bins = mag.shape[0]
    w = np.linspace(0.0, np.pi, n_bins)
    w_src = w + 2.0 * np.arctan2(float(alpha) * np.sin(w), 1.0 - float(alpha) * np.cos(w))
    idx_src = np.clip(w_src / np.pi * float(n_bins - 1), 0.0, float(n_bins - 1))
    idx0 = np.floor(idx_src).astype(int)
    idx1 = np.minimum(idx0 + 1, n_bins - 1)
    frac = (idx_src - idx0)[:, None]
    env_warped = (1.0 - frac) * env[idx0] + frac * env[idx1]

    # 2-bantlı doğal ses tınısı EQ: göğüs sıcaklığı (160-480 Hz) + anlaşılırlık/hava (2.2-5.5 kHz)
    if abs(tilt_db) > 0.05:
        freqs = np.linspace(0.0, 0.5 * float(sr), n_bins)
        db_to_log = np.log(10.0) / 20.0
        warm_band = np.exp(-0.5 * ((freqs - 280.0) / 180.0) ** 2)
        presence_band = 1.0 / (1.0 + (2200.0 / np.maximum(freqs, 50.0)) ** 2)
        high_roll = 1.0 / (1.0 + (freqs / 6200.0) ** 4)
        warm_db = -0.75 * float(tilt_db)
        pres_db = 0.90 * float(tilt_db)
        eq_log = (warm_db * warm_band + pres_db * presence_band) * db_to_log + np.log(high_roll + 1e-8)
        env_warped = env_warped + eq_log[:, None]

    new_mag = np.exp(np.clip(exc + env_warped, -18.0, 12.0))
    _, y = istft(new_mag * np.exp(1j * ang), nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    return np.nan_to_num(y[: len(x)], nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def _persona_parametreleri(persona: str, src_f0: float, rng: np.random.Generator) -> Dict[str, float]:
    """Doğal aralıkta [-6.8, +5.4] st kalarak (|ΔF0|>=3.2 st) konuşmacıyı anonimleştirir."""
    high_src = src_f0 >= 240.0
    mid_src = 175.0 <= src_f0 < 240.0

    if persona == "kisi_kalin_erkek":
        pitch = float(rng.uniform(-6.8, -5.4)) if high_src else float(rng.uniform(-5.6, -4.0))
        formant = float(rng.uniform(0.83, 0.88)) if high_src else float(rng.uniform(0.85, 0.90))
        tilt, hiz = -2.2, float(rng.uniform(0.92, 1.01))
    elif persona == "kisi_bariton_erkek":
        if high_src:
            pitch, formant = float(rng.uniform(-6.5, -5.0)), float(rng.uniform(0.85, 0.90))
        elif mid_src:
            pitch, formant = float(rng.uniform(-4.8, -3.4)), float(rng.uniform(0.88, 0.93))
        else:
            pitch, formant = float(rng.uniform(3.2, 4.1)), float(rng.uniform(1.06, 1.11))
        tilt, hiz = -1.2, float(rng.uniform(0.94, 1.04))
    elif persona == "kisi_genc_tenor":
        if high_src:
            pitch, formant = float(rng.uniform(-4.8, -3.4)), float(rng.uniform(0.88, 0.93))
        else:
            pitch, formant = float(rng.uniform(3.2, 4.4)), float(rng.uniform(1.05, 1.11))
        tilt, hiz = 0.8, float(rng.uniform(0.98, 1.07))
    elif persona == "kisi_alto_kadin":
        if high_src:
            pitch, formant = float(rng.uniform(-4.2, -3.2)), float(rng.uniform(0.89, 0.94))
            tilt = -0.8
        else:
            pitch, formant = float(rng.uniform(3.8, 5.1)), float(rng.uniform(1.11, 1.16))
            tilt = 0.6
        hiz = float(rng.uniform(0.94, 1.04))
    elif persona == "kisi_parlak_kadin":
        if high_src:
            pitch, formant = float(rng.uniform(3.2, 4.1)), float(rng.uniform(1.07, 1.13))
        else:
            pitch, formant = float(rng.uniform(4.4, 5.4)), float(rng.uniform(1.13, 1.18))
        tilt, hiz = 1.2, float(rng.uniform(0.97, 1.06))
    elif persona == "kisi_yorgun_yasli":
        if high_src or mid_src:
            pitch, formant = float(rng.uniform(-5.4, -3.6)), float(rng.uniform(0.86, 0.92))
        else:
            pitch, formant = float(rng.uniform(3.2, 4.3)), float(rng.uniform(1.08, 1.14))
        tilt, hiz = -1.8, float(rng.uniform(0.91, 0.96))
    else:
        raise ValueError(f"Bilinmeyen persona: {persona}")

    # Güvenlik: |pitch| en az 3.2 st ve [-6.8, +5.4] içinde kalsın
    if abs(pitch) < 3.2:
        pitch = -3.4 if pitch < 0 else 3.4
    pitch = float(np.clip(pitch, -6.8, 5.4))
    formant = float(np.clip(formant, 0.83, 1.18))
    hiz = float(np.clip(hiz, 0.91, 1.07))
    return {"pitch_st": pitch, "formant_oran": formant, "tilt_db": tilt, "hiz": hiz}


def anonimlestir_ses(
    x: np.ndarray,
    persona: str,
    src_f0: float,
    rng: np.random.Generator,
    sr: int = SR,
    denoise: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Gürültüyü sönümler, ardından F0 + anatomik formant + adaptif lifter + perde konturu uygular."""
    temiz = gurultu_sonumle(x, sr=sr) if denoise else np.asarray(x, dtype=np.float32)
    prm = _persona_parametreleri(persona, src_f0=src_f0, rng=rng)
    f_pitch = 2.0 ** (prm["pitch_st"] / 12.0)
    hiz = prm["hiz"]
    beta_formant = prm["formant_oran"]
    target_f0 = max(65.0, float(src_f0) * f_pitch)
    lifter = int(np.clip(round(0.72 * float(sr) / target_f0), 18, 46))

    # 1) Yüksek çözünürlüklü Tepe-kilitli faz vokoderi (n_fft=2048) + yeniden örnekleme
    rate = hiz / f_pitch
    y_ts = _phase_vocoder_locked(temiz, rate=rate, n_fft=2048, hop=128)
    n_hedef = max(sr // 2, int(round(len(temiz) / hiz)))
    t_norm = np.linspace(0.0, max(0, len(y_ts) - 1), n_hedef, dtype=np.float64)

    # Çok hafif yavaş perde-kontur bükmesi (±0.35 st): prosodi imzasını kırar, doğallığı bozmaz
    f_mod = float(rng.uniform(0.55, 0.85))
    faz = float(rng.uniform(0.0, 2.0 * np.pi))
    delta_rate = (2.0 ** (0.35 / 12.0)) - 1.0  # ~0.0204
    amp_samp = (delta_rate / (2.0 * np.pi * f_mod)) * float(sr) * 0.5
    t_sec = np.arange(n_hedef, dtype=np.float64) / float(sr)
    idx_warp = np.clip(t_norm + amp_samp * np.sin(2.0 * np.pi * f_mod * t_sec + faz), 0.0, max(0, len(y_ts) - 1))

    y_ps = np.interp(idx_warp, np.arange(len(y_ts), dtype=np.float64), y_ts.astype(np.float64)).astype(np.float32)

    # 2) Anatomik formant düzeltmesi + adaptif kepstral lifter + 2-bantlı tını EQ
    gamma = beta_formant / f_pitch
    alpha = float(np.clip((1.0 - gamma) / (1.0 + gamma), -0.22, 0.22))
    y_out = _cepstral_formant_warp(
        y_ps,
        alpha=alpha,
        tilt_db=prm["tilt_db"],
        n_fft=1024,
        hop=128,
        lifter=lifter,
        sr=sr,
    )

    # 3) Yorgun/yaşlı karakter için çok hafif doğal nefes dokusu + mikro-tremolo
    if persona == "kisi_yorgun_yasli":
        t = np.arange(len(y_out), dtype=np.float64) / float(sr)
        tremolo = 1.0 + 0.018 * np.sin(2.0 * np.pi * float(rng.uniform(4.8, 6.0)) * t)
        sos_lp = butter(2, 10.0, btype="lowpass", fs=float(sr), output="sos")
        zarf = np.maximum(0.0, sosfiltfilt(sos_lp, np.abs(y_out.astype(np.float64))))
        sos_bp = butter(2, [450.0, 2600.0], btype="bandpass", fs=float(sr), output="sos")
        nefes = sosfiltfilt(sos_bp, rng.normal(0.0, 1.0, size=len(y_out)))
        nefes /= max(float(np.std(nefes)), 1e-8)
        y_out = (y_out.astype(np.float64) * tremolo + 0.07 * zarf * nefes).astype(np.float32)

    rms_in = float(np.sqrt(np.mean(temiz.astype(np.float64) ** 2)))
    rms_out = float(np.sqrt(np.mean(y_out.astype(np.float64) ** 2)))
    if rms_out > 1e-8 and rms_in > 1e-8:
        y_out = (y_out * (rms_in / rms_out)).astype(np.float32)

    return np.clip(y_out, -0.96, 0.96).astype(np.float32), prm


def aktif_1sn_pencere_al(ses: np.ndarray, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Konuşma enerjisi taşıyan bölgeden rastgele hizalanmış 1.0 sn (16000) pencere keser."""
    arr = np.asarray(ses, dtype=np.float32)
    if len(arr) <= sr:
        pad = sr - len(arr)
        sol = int(rng.integers(0, pad + 1))
        out = np.zeros(sr, dtype=np.float32)
        out[sol : sol + len(arr)] = arr
        return out

    blok = 800  # 50 ms
    n_blok = len(arr) // blok
    blok_rms = np.sqrt(np.mean(arr[: n_blok * blok].reshape(n_blok, blok) ** 2, axis=1))
    tepe = float(np.max(blok_rms))
    aktif_bloklar = np.where(blok_rms >= max(0.008, 0.20 * tepe))[0]

    if len(aktif_bloklar) == 0:
        bas = int(rng.integers(0, len(arr) - sr + 1))
        return arr[bas : bas + sr].copy()

    secili_blok = int(rng.choice(aktif_bloklar))
    merkez = secili_blok * blok + blok // 2
    kaydirma = int(rng.integers(-int(0.45 * sr), int(0.45 * sr) + 1))
    bas = max(0, min(len(arr) - sr, merkez - sr // 2 + kaydirma))
    pencere = arr[bas : bas + sr].copy()

    fade = 160
    rampa = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    pencere[:fade] *= rampa
    pencere[-fade:] *= rampa[::-1]
    return pencere


def _enkaz_bogukluk(x: np.ndarray, cutoff_hz: float, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Kademeli beton/toprak soğurması + 220-420 Hz kapalı boşluk rezonansı."""
    sos_lp = butter(2, float(cutoff_hz), btype="lowpass", fs=float(sr), output="sos")
    y = sosfiltfilt(sos_lp, x.astype(np.float64))
    f_res = float(rng.uniform(220.0, 420.0))
    sos_res = butter(2, [f_res * 0.72, f_res * 1.38], btype="bandpass", fs=float(sr), output="sos")
    y = y + 0.35 * sosfiltfilt(sos_res, y)
    return y.astype(np.float32)


def _mikrofon_bandpass(x: np.ndarray, low_hz: float, high_hz: float, sr: int = SR, drive: float = 1.0) -> np.ndarray:
    sos = butter(3, [float(low_hz), float(high_hz)], btype="bandpass", fs=float(sr), output="sos")
    y = sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)
    if drive > 1.05:
        y = np.tanh(y * drive) / np.tanh(drive)
    return y.astype(np.float32)


def _kapali_alan_yanki(x: np.ndarray, rt60_s: float, wet: float, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Frekans bağımlı sönümlü (tizler 2x hızlı sönen) gerçekçi oda/enkaz yankısı."""
    rir_len = min(int(round(rt60_s * sr)), sr)
    rir_low = np.zeros(rir_len, dtype=np.float64)
    rir_high = np.zeros(rir_len, dtype=np.float64)
    rir_low[0] = 1.0
    rir_high[0] = 1.0

    for _ in range(int(rng.integers(6, 12))):
        t_idx = int(rng.integers(int(0.006 * sr), min(rir_len - 1, int(0.075 * sr))))
        amp = float(rng.uniform(0.15, 0.45)) * float(rng.choice([-1.0, 1.0]))
        rir_low[t_idx] += amp
        rir_high[t_idx] += amp * 0.7

    t = np.arange(rir_len, dtype=np.float64) / float(sr)
    noise_tail = rng.normal(0.0, 1.0, size=rir_len)
    tail_low = noise_tail * np.exp(-6.9078 * t / max(rt60_s, 0.08)) * 0.18
    tail_high = noise_tail * np.exp(-6.9078 * t / max(rt60_s * 0.5, 0.05)) * 0.18
    bas_mask = int(0.010 * sr)
    tail_low[:bas_mask] = 0.0
    tail_high[:bas_mask] = 0.0
    rir_low += tail_low
    rir_high += tail_high

    sos_lp = butter(2, 1800.0, btype="lowpass", fs=float(sr), output="sos")
    sos_hp = butter(2, 1800.0, btype="highpass", fs=float(sr), output="sos")
    x64 = x.astype(np.float64)
    y_low = fftconvolve(sosfiltfilt(sos_lp, x64), rir_low, mode="full")[: len(x)]
    y_high = fftconvolve(sosfiltfilt(sos_hp, x64), rir_high, mode="full")[: len(x)]
    y_wet = y_low + y_high

    rms_in = float(np.sqrt(np.mean(x64 * x64)))
    rms_w = float(np.sqrt(np.mean(y_wet * y_wet)))
    if rms_w > 1e-8 and rms_in > 1e-8:
        y_wet *= rms_in / rms_w
    return ((1.0 - wet) * x + wet * y_wet).astype(np.float32)


def _jenerator_gurultu(n: int, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Doğal geniş bant motor/jeneratör uğultusu (keskin saf sinüssüz)."""
    white = rng.normal(0.0, 1.0, size=n)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    brown = np.fft.irfft(np.fft.rfft(white) / np.maximum(freqs, 15.0) ** 0.85, n=n)
    sos_motor = butter(2, [45.0, 190.0], btype="bandpass", fs=float(sr), output="sos")
    rumble = sosfiltfilt(sos_motor, white)
    sig = 0.60 * brown / max(float(np.std(brown)), 1e-8) + 0.40 * rumble / max(float(np.std(rumble)), 1e-8)
    return sig.astype(np.float32)


def _ruzgar_ortam_gurultu(n: int, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Dış ortam / rüzgâr / hafif fan uğultusu."""
    t = np.arange(n, dtype=np.float64) / float(sr)
    white = rng.normal(0.0, 1.0, size=n)
    sos = butter(2, float(rng.uniform(400.0, 1300.0)), btype="lowpass", fs=float(sr), output="sos")
    lpf_noise = sosfiltfilt(sos, white)
    zarf = 0.65 + 0.35 * np.sin(2.0 * np.pi * float(rng.uniform(0.35, 1.3)) * t + float(rng.uniform(0, 6.28)))
    sig = lpf_noise * zarf + 0.14 * white
    sig /= max(float(np.std(sig)), 1e-8)
    return sig.astype(np.float32)


def _snr_karistir(sig: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    s = sig.astype(np.float64)
    no = noise.astype(np.float64)
    if len(no) < len(s):
        no = np.tile(no, int(np.ceil(len(s) / max(1, len(no)))))
    no = no[: len(s)]
    s_rms = float(np.sqrt(np.mean(s * s)))
    n_rms = float(np.sqrt(np.mean(no * no)))
    if s_rms < 1e-8 or n_rms < 1e-8:
        return s.astype(np.float32)
    oran = 10.0 ** (float(snr_db) / 20.0)
    return (s + (s_rms / (n_rms * oran)) * no).astype(np.float32)


def humanize_synthetic_speech(x: np.ndarray, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Sentetik (espeak-ng vb.) konuşmadaki tiz robotik vızıltıyı yumuşatıp doğallaştırır."""
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) < 512:
        return arr.astype(np.float32)

    # 1) 250-650 Hz sıcak göğüs gövdesi (+2.5 dB -> ~0.33 lineer ek katkı)
    sos_warm = butter(2, [250.0, 650.0], btype="bandpass", fs=float(sr), output="sos")
    warm = sosfiltfilt(sos_warm, arr)
    arr = arr + 0.33 * warm

    # 2) Üst tiz mekanik vızıltıyı yumuşatmak için 4.2 kHz nazik alçak geçiren filtre
    sos_lp = butter(2, 4200.0, btype="lowpass", fs=float(sr), output="sos")
    arr = sosfiltfilt(sos_lp, arr)

    # 3) Hafif erken oda yansıması (RT60=0.14 s, wet=0.18)
    y = _kapali_alan_yanki(arr.astype(np.float32), rt60_s=0.14, wet=0.18, rng=rng, sr=sr)

    rms_in = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    rms_out = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    if rms_out > 1e-8 and rms_in > 1e-8:
        y = (y * (rms_in / rms_out)).astype(np.float32)
    return np.clip(y, -0.96, 0.96).astype(np.float32)


def ortam_uygula(
    ses_parca: np.ndarray,
    ortam: str,
    rng: np.random.Generator,
    gercek_arka_planlar: Sequence[np.ndarray] = (),
) -> Tuple[np.ndarray, float]:
    """Anonimleştirilmiş konuşma parçasına gürültüsü sönümlenmiş, insan-odaklı akustik profiller uygular."""
    n = len(ses_parca)
    pencere = ses_parca.copy()
    snr_db = 99.0

    if ortam == "temiz_yakin":
        pencere = pencere * float(rng.uniform(0.75, 1.05))
        snr_db = 40.0

    elif ortam == "temiz_mesafe":
        pencere = pencere * float(rng.uniform(0.48, 0.85)) + rng.normal(0.0, float(rng.uniform(0.0002, 0.0006)), size=n).astype(np.float32)
        snr_db = 32.0

    elif ortam == "hafif_oda_yanki":
        pencere = _kapali_alan_yanki(
            pencere,
            rt60_s=float(rng.uniform(0.15, 0.38)),
            wet=float(rng.uniform(0.18, 0.34)),
            rng=rng,
        )
        pencere *= float(rng.uniform(0.55, 0.95))

    elif ortam == "enkaz_boguk_temiz":
        pencere = _enkaz_bogukluk(pencere, cutoff_hz=float(rng.uniform(1350.0, 2700.0)), rng=rng)
        pencere = _kapali_alan_yanki(
            pencere,
            rt60_s=float(rng.uniform(0.14, 0.30)),
            wet=float(rng.uniform(0.16, 0.30)),
            rng=rng,
        )
        pencere *= float(rng.uniform(0.45, 0.90))

    elif ortam == "uzak_kisik_temiz":
        pencere = _enkaz_bogukluk(pencere, cutoff_hz=float(rng.uniform(1800.0, 3400.0)), rng=rng)
        pencere = _kapali_alan_yanki(pencere, rt60_s=0.25, wet=0.22, rng=rng)
        max_abs = max(float(np.max(np.abs(pencere))), 1e-6)
        pencere = pencere / max_abs * float(rng.uniform(0.16, 0.42))
        snr_db = float(rng.uniform(18.0, 26.0))
        pencere = _snr_karistir(pencere, _ruzgar_ortam_gurultu(n, rng), snr_db=snr_db)

    elif ortam == "hafif_ortam_snr":
        snr_db = float(rng.uniform(14.0, 22.0))
        if gercek_arka_planlar and rng.random() < 0.5:
            bg = rng.choice(gercek_arka_planlar)
            if len(bg) >= n:
                bas = int(rng.integers(0, len(bg) - n + 1))
                noise = bg[bas : bas + n]
            else:
                noise = np.tile(bg, int(np.ceil(n / max(1, len(bg)))))[:n]
        else:
            noise = _ruzgar_ortam_gurultu(n, rng)
        pencere = _snr_karistir(pencere, noise, snr_db=snr_db)
        pencere *= float(rng.uniform(0.55, 0.95))

    elif ortam == "mikrofon_karakter":
        pencere = _mikrofon_bandpass(
            pencere,
            low_hz=float(rng.uniform(140.0, 220.0)),
            high_hz=float(rng.uniform(4400.0, 5200.0)),
            drive=float(rng.uniform(1.02, 1.25)),
        )
        pencere *= float(rng.uniform(0.60, 0.95))

    else:
        raise ValueError(f"Bilinmeyen ortam profili: {ortam}")

    tepe = float(np.max(np.abs(pencere)))
    if tepe > 0.96:
        pencere = pencere * (0.94 / tepe)
    return pencere.astype(np.float32), (round(snr_db, 2) if snr_db < 90.0 else 99.0)


def _dosyalari_topla(girdiler: Sequence[str]) -> List[Path]:
    uzantilar = {".wav", ".m4a", ".mp3", ".aac", ".ogg", ".flac", ".wma"}
    bulunan: List[Path] = []
    for g in girdiler:
        p = Path(g)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in uzantilar:
                    bulunan.append(f)
        elif p.is_file():
            bulunan.append(p)
        else:
            for m in sorted(glob.glob(g)):
                mp = Path(m)
                if mp.is_file():
                    bulunan.append(mp)
    return bulunan


def main() -> None:
    parser = argparse.ArgumentParser(description="Konuşmacı-Anonimleştirilmiş Enkaz Akustiği Ses Çoğaltma")
    parser.add_argument("--girdi", nargs="+", required=True, help="Kaynak ses klasörü veya dosyaları")
    parser.add_argument("--cikti", required=True, help="Çıktı klasörü")
    parser.add_argument("--adet-basi", type=int, default=50, help="Her kaynak sesten üretilecek V2 varyasyon sayısı")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arka-plan-dizini", default="", help="İsteğe bağlı gerçek environmental_noise/*.wav klasörü")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    kaynaklar = _dosyalari_topla(args.girdi)
    if not kaynaklar:
        raise FileNotFoundError(f"Girdi ses dosyası bulunamadı: {args.girdi}")

    gercek_bg: List[np.ndarray] = []
    if args.arka_plan_dizini:
        for bp in _dosyalari_topla([args.arka_plan_dizini]):
            gercek_bg.append(ses_oku_16k(bp))

    cikti_kok = Path(args.cikti)
    ham_dir = cikti_kok / "ham_help_speech"
    demo_dir = cikti_kok / "ornek_dinle_anonim"
    aug_dir = cikti_kok / "cogaltilmis_help_speech"
    for d in (ham_dir, demo_dir, aug_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    meta_satirlar: List[Dict[str, object]] = []
    demo_sayac = 0

    for k_idx, yol in enumerate(kaynaklar, 1):
        kaynak_id = f"k{k_idx:02d}"
        ham = ses_oku_16k(yol)
        src_f0 = estimate_f0(ham, sr=SR)
        ham_yol = ham_dir / f"insan_{kaynak_id}.wav"
        wav_kaydet_16k(ham_yol, ham, sr=SR)
        print(f"[HAM {k_idx}/{len(kaynaklar)}] {yol.name} -> {ham_yol.name} ({len(ham)/SR:.2f} sn, F0={src_f0:.1f} Hz)")

        persona_sesler: Dict[str, Tuple[np.ndarray, Dict[str, float]]] = {}
        for persona in PERSONALAR:
            anon_tam, prm = anonimlestir_ses(ham, persona=persona, src_f0=src_f0, rng=rng, sr=SR)
            persona_sesler[persona] = (anon_tam, prm)

        demo_ortamlar = ("temiz_yakin", "hafif_oda_yanki", "enkaz_boguk_temiz", "uzak_kisik_temiz", "hafif_ortam_snr", "mikrofon_karakter")
        if k_idx <= 6:
            for d_off in range(2):
                p_idx = (k_idx - 1 + d_off * 3) % len(PERSONALAR)
                p_ad = PERSONALAR[p_idx]
                o_ad = demo_ortamlar[(k_idx - 1 + d_off) % len(demo_ortamlar)]
                anon_tam, _ = persona_sesler[p_ad]
                demo_ses, _ = ortam_uygula(anon_tam, ortam=o_ad, rng=rng, gercek_arka_planlar=gercek_bg)
                demo_sayac += 1
                demo_yol = demo_dir / f"demo_{demo_sayac:02d}_{kaynak_id}_{p_ad}_{o_ad}.wav"
                wav_kaydet_16k(demo_yol, demo_ses, sr=SR)

        for v_idx in range(args.adet_basi):
            persona = PERSONALAR[v_idx % len(PERSONALAR)]
            ortam = ORTAMLAR[(v_idx // len(PERSONALAR) + v_idx) % len(ORTAMLAR)]
            anon_tam, prm = persona_sesler[persona]
            pencere = aktif_1sn_pencere_al(anon_tam, rng, sr=SR)
            klip, snr_db = ortam_uygula(pencere, ortam=ortam, rng=rng, gercek_arka_planlar=gercek_bg)

            ad = f"insan_{kaynak_id}_{v_idx:03d}_{persona}_{ortam}.wav"
            wav_kaydet_16k(aug_dir / ad, klip, sr=SR)
            rms = float(np.sqrt(np.mean(klip.astype(np.float64) ** 2)))
            meta_satirlar.append(
                {
                    "dosya": f"cogaltilmis_help_speech/{ad}",
                    "kaynak_id": kaynak_id,
                    "persona": persona,
                    "ortam": ortam,
                    "src_f0_hz": round(src_f0, 1),
                    "pitch_st": round(prm["pitch_st"], 2),
                    "formant_oran": round(prm["formant_oran"], 3),
                    "hiz": round(prm["hiz"], 3),
                    "snr_db": snr_db,
                    "sure_sn": round(len(klip) / float(SR), 2),
                    "rms": round(rms, 5),
                }
            )

    meta_yol = cikti_kok / "ozet_metadata.csv"
    with open(meta_yol, "w", encoding="utf-8", newline="") as f:
        alanlar = [
            "dosya",
            "kaynak_id",
            "persona",
            "ortam",
            "src_f0_hz",
            "pitch_st",
            "formant_oran",
            "hiz",
            "snr_db",
            "sure_sn",
            "rms",
        ]
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(meta_satirlar)

    print(f"\n[TAMAM] {len(kaynaklar)} ham | {demo_sayac} tam demo ({demo_dir.name}/) | {len(meta_satirlar)} egitim WAV -> {cikti_kok}")


if __name__ == "__main__":
    main()
