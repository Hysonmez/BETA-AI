"""Harmonic-comb drone cue from the Welch spectra stored by analiz.py.

hs[t] = max over f0 in [F0_MIN, F0_MAX] of the mean prominence (dB above a local median) at k*f0, k=1..K.
A rotor hum gives a high hs with a slowly varying f0; broadband noise gives a low hs.
"""
import numpy as np
from scipy.ndimage import median_filter

F0_MIN, F0_MAX, K = 90.0, 420.0, 8


def prominence(db, f):
    base = median_filter(db, size=(1, 31), mode="nearest")
    return np.clip(db - base, 0, 25)


def harmonic_sum(db, f, f0_min=F0_MIN, f0_max=F0_MAX, k=K):
    db = db.astype(np.float32)
    p = prominence(db, f)
    df = f[1] - f[0]
    f0s = np.arange(f0_min, f0_max, df / 2)
    best = np.zeros(len(db), np.float32)
    bestf = np.zeros(len(db), np.float32)
    for f0 in f0s:
        idx = [int(round(h * f0 / df)) for h in range(1, k + 1) if h * f0 < f[-1] - 2 * df]
        # allow +-1 bin jitter per harmonic
        acc = 0
        for i in idx:
            acc = acc + p[:, i - 1:i + 2].max(axis=1)
        v = acc / len(idx)
        m = v > best
        best[m] = v[m]
        bestf[m] = f0
    return best, bestf
