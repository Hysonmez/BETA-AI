"""TAYF ön işleme modülü — yalnızca numpy kullanır (T3 Gemstone O1 kartında aynen çalışır).

Girdi: 50 kS/s hızında 0.5 sn'lik karmaşık IQ penceresi (complex64[25000]).
Çıktı: 128×256 boyutunda normalize edilmiş log-güç spektrogramı (float32[128, 256]).
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE_HZ = 50_000
WINDOW_SAMPLES = 25_000
NFFT = 128
HOP = 97
N_FRAMES = 256
EPS = 1e-10
NORM_EPS = 1e-8

_HANN_WIN = np.hanning(NFFT).astype(np.float32)


def spektrogram(iq: np.ndarray) -> np.ndarray:
    """complex64[25000] IQ penceresinden normalize float32[128, 256] spektrogram üretir.

    STFT parametreleri:
    - nfft = 128, hop = 97, Hann penceresi, fftshift
    - 256 zaman dilimi (eksik kalan son dilimler sıfır güçle tamamlanır)
    - log10(|S|^2 + 1e-10)
    - pencere başına ortalama ve standart sapma ile normalize
    """
    x = np.asarray(iq, dtype=np.complex64).ravel()
    n = len(x)

    pwr = np.zeros((NFFT, N_FRAMES), dtype=np.float32)
    n_avail = 0 if n < NFFT else min(N_FRAMES, 1 + (n - NFFT) // HOP)

    if n_avail > 0:
        starts = np.arange(n_avail, dtype=np.int64) * HOP
        idx = starts[:, None] + np.arange(NFFT, dtype=np.int64)[None, :]
        frames = x[idx] * _HANN_WIN[None, :]
        spec = np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1)
        frame_pwr = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        pwr[:, :n_avail] = frame_pwr.T

    log_s = np.log10(pwr.astype(np.float64) + EPS)
    mean = float(log_s.mean())
    std = float(log_s.std())
    norm_s = (log_s - mean) / (std + NORM_EPS)
    return norm_s.astype(np.float32)
