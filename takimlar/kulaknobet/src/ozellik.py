"""Shared log-mel front-end for KulakNöbet (training, evaluation and the live app).

NumPy + Python stdlib only (runs on the board's Cortex-A53; no scipy/librosa/soundfile).
The same file is imported by training (Colab), src/degerlendir.py and src/canli.py, so features are
bit-for-bit the same pipeline everywhere.

Framing (documented choice; docs/04 asks for 96 frames, which plain hop-160/400 framing of 15,360 samples
does not give (94). Tested in training/tests/test_ozellik.py):
  * input: 15,360 float32 samples at 16 kHz (0.96 s)
  * the window is reflect-padded by 120 samples on each side -> 15,600 samples
  * 96 frames, frame i = padded[160*i : 160*i + 400]  (hop 160, frame length 400)
    -> frame i is centred on original sample 160*i + 80
  * periodic Hann(400), zero-padded to n_fft = 512, |rfft|^2 -> 257 power bins
  * 64 HTK-mel triangular bands, 50-8000 Hz (matrix precomputed in mel_filtre.npy)
  * log(mel + 1e-6) -> (96, 64), then per-mel-bin standardisation with training stats.
All arithmetic is float64 internally (NumPy 1.x and 2.x give the same result); output is float32.
"""
from __future__ import annotations

import json
import struct
import wave
from math import gcd
from pathlib import Path

import numpy as np

SR = 16000
PENCERE = 15360          # samples per model window (0.96 s)
N_FFT = 512
KARE_UZ = 400            # frame (window) length
HOP = 160
N_MEL = 64
F_MIN = 50.0
F_MAX = 8000.0
N_KARE = 96
PAD = (KARE_UZ - HOP) // 2   # 120 samples reflect padding each side
LOG_EPS = 1e-6

BURASI = Path(__file__).resolve().parent
MEL_YOLU = BURASI / "mel_filtre.npy"
NORM_YOLU = BURASI / "normalizasyon.json"

_onbellek: dict = {}


# ----------------------------------------------------------------------------- filter bank

def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filtre_olustur() -> np.ndarray:
    """HTK-style triangular mel filter bank, shape (N_FFT//2+1, N_MEL), peak 1 per band."""
    fft_hz = np.arange(N_FFT // 2 + 1, dtype=np.float64) * SR / N_FFT
    kenar_hz = _mel_to_hz(np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MEL + 2))
    W = np.zeros((N_FFT // 2 + 1, N_MEL), dtype=np.float64)
    for m in range(N_MEL):
        sol, orta, sag = kenar_hz[m], kenar_hz[m + 1], kenar_hz[m + 2]
        yukselen = (fft_hz - sol) / (orta - sol)
        dusen = (sag - fft_hz) / (sag - orta)
        W[:, m] = np.maximum(0.0, np.minimum(yukselen, dusen))
    return W.astype(np.float32)


def mel_filtre() -> np.ndarray:
    """Load the precomputed filter bank (never recomputed at runtime)."""
    if "mel" not in _onbellek:
        W = np.load(MEL_YOLU, allow_pickle=False)
        if W.shape != (N_FFT // 2 + 1, N_MEL):
            raise ValueError(f"mel_filtre.npy has shape {W.shape}")
        _onbellek["mel"] = W.astype(np.float64)
    return _onbellek["mel"]


def hann_periyodik(n: int = KARE_UZ) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / n)


_KARE_INDEKS = HOP * np.arange(N_KARE)[:, None] + np.arange(KARE_UZ)[None, :]   # (96, 400)


# ----------------------------------------------------------------------------- features

def log_mel(x: np.ndarray) -> np.ndarray:
    """Unnormalised log-mel of one window: (15360,) -> (96, 64) float32."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.shape[0] != PENCERE:
        raise ValueError(f"expected {PENCERE} samples, got {x.shape[0]}")
    xp = np.pad(x, (PAD, PAD), mode="reflect")
    kareler = xp[_KARE_INDEKS] * hann_periyodik()                    # (96, 400)
    spektrum = np.fft.rfft(kareler, n=N_FFT, axis=1)                 # (96, 257) complex128
    guc = spektrum.real ** 2 + spektrum.imag ** 2
    mel = guc @ mel_filtre()                                         # (96, 64)
    return np.log(mel + LOG_EPS).astype(np.float32)


def normalizasyon_yukle(yol: str | Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    yol = Path(yol) if yol else NORM_YOLU
    anahtar = ("norm", str(yol))
    if anahtar not in _onbellek:
        d = json.loads(Path(yol).read_text(encoding="utf-8"))
        ort = np.asarray(d["ortalama"], dtype=np.float64)
        std = np.asarray(d["std"], dtype=np.float64)
        if ort.shape != (N_MEL,) or std.shape != (N_MEL,):
            raise ValueError("normalizasyon.json must hold 64 'ortalama' and 64 'std' values")
        _onbellek[anahtar] = (ort, np.maximum(std, 1e-5))
    return _onbellek[anahtar]


def normalize(lm: np.ndarray, ort: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((np.asarray(lm, dtype=np.float64) - ort) / std).astype(np.float32)


def ozellik(x: np.ndarray, norm: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Model input for one window: (15360,) float32 -> (1, 1, 96, 64) float32, standardised."""
    ort, std = norm if norm is not None else normalizasyon_yukle()
    return normalize(log_mel(x), ort, std)[None, None, :, :]


def pencereler(x: np.ndarray, hop: int = PENCERE) -> np.ndarray:
    """Cut a 1-D signal into windows of PENCERE samples with the given hop (no padding). (n, 15360)."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.shape[0] < PENCERE:
        return np.zeros((0, PENCERE), dtype=np.float32)
    n = 1 + (x.shape[0] - PENCERE) // hop
    idx = hop * np.arange(n)[:, None] + np.arange(PENCERE)[None, :]
    return x[idx]


# ----------------------------------------------------------------------------- WAV I/O (stdlib)

def wav_oku(yol: str | Path) -> tuple[np.ndarray, int]:
    """Read a RIFF/WAVE file -> (mono float32 in [-1, 1), sample rate).

    Supports PCM 8/16/24/32-bit, IEEE float 32/64 and WAVE_FORMAT_EXTENSIBLE. Multi-channel is averaged.
    Own parser because Python 3.10's `wave` rejects float/extensible files.
    """
    veri = Path(yol).read_bytes()
    if len(veri) < 12 or veri[:4] != b"RIFF" or veri[8:12] != b"WAVE":
        raise ValueError(f"{yol}: not a RIFF/WAVE file")
    konum, fmt, ham = 12, None, None
    while konum + 8 <= len(veri):
        kimlik, boyut = veri[konum:konum + 4], struct.unpack("<I", veri[konum + 4:konum + 8])[0]
        govde = veri[konum + 8:konum + 8 + boyut]
        if kimlik == b"fmt ":
            fmt = govde
        elif kimlik == b"data":
            ham = govde
        konum += 8 + boyut + (boyut & 1)
    if fmt is None or ham is None:
        raise ValueError(f"{yol}: missing fmt or data chunk")
    etiket, kanal, sr = struct.unpack("<HHI", fmt[:8])
    bit = struct.unpack("<H", fmt[14:16])[0]
    if etiket == 0xFFFE and len(fmt) >= 26:
        etiket = struct.unpack("<H", fmt[24:26])[0]
    ornek_bayt = bit // 8
    n = len(ham) // (ornek_bayt * kanal)
    ham = ham[: n * ornek_bayt * kanal]
    if etiket == 1 and bit == 16:
        x = np.frombuffer(ham, dtype="<i2").astype(np.float32) / 32768.0
    elif etiket == 1 and bit == 32:
        x = (np.frombuffer(ham, dtype="<i4").astype(np.float64) / 2147483648.0).astype(np.float32)
    elif etiket == 1 and bit == 24:
        b = np.frombuffer(ham, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = (v.astype(np.float64) / 8388608.0).astype(np.float32)
    elif etiket == 1 and bit == 8:
        x = (np.frombuffer(ham, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif etiket == 3 and bit == 32:
        x = np.frombuffer(ham, dtype="<f4").astype(np.float32)
    elif etiket == 3 and bit == 64:
        x = np.frombuffer(ham, dtype="<f8").astype(np.float32)
    else:
        raise ValueError(f"{yol}: unsupported WAV format tag {etiket}, {bit} bit")
    if kanal > 1:
        x = x.reshape(-1, kanal).mean(axis=1, dtype=np.float64).astype(np.float32)
    return x, int(sr)


def wav_yaz(yol: str | Path, x: np.ndarray, sr: int = SR) -> None:
    """Write mono 16-bit PCM WAV (values clipped to [-1, 1])."""
    y = np.clip(np.round(np.asarray(x, dtype=np.float64) * 32767.0), -32768, 32767).astype("<i2")
    Path(yol).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(yol), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(y.tobytes())


# ----------------------------------------------------------------------------- resampling (pure NumPy)

def _kaiser_lowpass(up: int, down: int) -> np.ndarray:
    """Same FIR as scipy.signal.resample_poly(window=('kaiser', 5.0)): firwin(2*10*max+1, 1/max) * up."""
    anahtar = ("fir", up, down)
    if anahtar not in _onbellek:
        max_oran = max(up, down)
        yarim = 10 * max_oran
        n = 2 * yarim + 1
        m = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
        fc = 1.0 / max_oran
        h = fc * np.sinc(fc * m) * np.kaiser(n, 5.0)
        h = h / h.sum() * up
        _onbellek[anahtar] = (h, yarim)
    return _onbellek[anahtar]


def yeniden_ornekle(x: np.ndarray, sr_giris: int, sr_cikis: int = SR) -> np.ndarray:
    """Rational polyphase resampling, numerically equivalent to scipy.signal.resample_poly(x, up, down).

    Pure NumPy so the board does not need scipy. Output length = ceil(len(x) * up / down).
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    g = gcd(int(sr_cikis), int(sr_giris))
    up, down = int(sr_cikis) // g, int(sr_giris) // g
    if up == down == 1:
        return x.astype(np.float32)
    h, yarim = _kaiser_lowpass(up, down)
    n_giris = x.shape[0]
    n_cikis = -(-n_giris * up // down)
    on_pad = down - yarim % down
    h = np.concatenate([np.zeros(on_pad), h])
    on_atla = (yarim + on_pad) // down
    t = (np.arange(n_cikis) + on_atla) * down
    if up == 1:
        # integer decimation (e.g. 48 kHz -> 16 kHz, the live-app path): one full convolution, then pick samples
        tam = np.convolve(x, h)
        tam = np.concatenate([tam, np.zeros(max(0, int(t[-1]) + 1 - tam.shape[0]))])
        return tam[t].astype(np.float32)
    # y_full[n] = sum_i x[i] * h[n*down - i*up]  (upfirdn); we need n = on_atla .. on_atla + n_cikis - 1
    K = -(-h.shape[0] // up)
    hp = np.concatenate([h, np.zeros(K * up - h.shape[0])])
    i_max = t // up
    faz = t - i_max * up
    j = np.arange(K)
    idx = i_max[:, None] - j[None, :]                    # input indices (n_cikis, K)
    katsayi = hp[faz[:, None] + j[None, :] * up]
    gecerli = (idx >= 0) & (idx < n_giris)
    xs = np.where(gecerli, x[np.clip(idx, 0, n_giris - 1)], 0.0)
    return (xs * katsayi).sum(axis=1).astype(np.float32)


if __name__ == "__main__":
    # Regenerate the precomputed filter bank (run once, commit the .npy).
    np.save(MEL_YOLU, mel_filtre_olustur(), allow_pickle=False)
    print("wrote", MEL_YOLU)
