"""Ön işleme: yalnızca NumPy. Vuruş algılama, normalizasyon, log-mel (64 x 32). Kartta CPU'da çalışır."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SR = 16000
N_FFT = 512
HOP = 250          # 0,5 s = 8000 örnek -> 32 çerçeve
N_MELS = 64
N_FRAMES = 32
KESIT = SR // 2    # 0,5 s
ON_PAY = 32        # vuruş anından 2 ms önce başla; vuruş cephesi kesilmesin
_CERCEVE = 64      # vuruş algılama pencere boyu (4 ms)


def vurus_bul(akis, esik_db=18.0, taban=None):
    """İlk ani enerji artışının örnek indeksi (yoksa None).

    Enerji, gürültü tabanının esik_db üstüne çıktığında vuruş sayılır. taban verilmezse
    pencerenin medyan enerjisi taban kabul edilir (pencerenin çoğu sessizse doğru çalışır).
    """
    akis = np.asarray(akis, dtype=np.float32)
    n = len(akis) // _CERCEVE
    if n < 4:
        return None
    enerji = (akis[: n * _CERCEVE].reshape(n, _CERCEVE) ** 2).mean(axis=1)
    if taban is None:
        taban = float(np.median(enerji))
    esik = max(taban, 1e-10) * 10 ** (esik_db / 10)
    idx = np.nonzero(enerji > esik)[0]
    return int(idx[0] * _CERCEVE) if len(idx) else None


def gurultu_tabani(akis):
    akis = np.asarray(akis, dtype=np.float32)
    n = len(akis) // _CERCEVE
    return float(np.median((akis[: n * _CERCEVE].reshape(n, _CERCEVE) ** 2).mean(axis=1))) if n else 1e-10


def kes_normalle(akis, baslangic=0):
    x = np.asarray(akis[baslangic: baslangic + KESIT], dtype=np.float32)
    if len(x) < KESIT:
        x = np.pad(x, (0, KESIT - len(x)))
    return x / (np.max(np.abs(x)) + 1e-9)


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1.0)


def mel_filtre(sr=SR, n_fft=N_FFT, n_mels=N_MELS):
    mel_pts = np.linspace(_hz_to_mel(0), _hz_to_mel(sr / 2), n_mels + 2)
    hz = _mel_to_hz(mel_pts)
    frek = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(frek)), dtype=np.float32)
    for m in range(n_mels):
        l, c, r = hz[m], hz[m + 1], hz[m + 2]
        fb[m] = np.maximum(0, np.minimum((frek - l) / (c - l), (r - frek) / (r - c)))
    return fb


_FB = mel_filtre()
_WIN = np.hanning(N_FFT).astype(np.float32)


def log_mel(x):
    """x: 0,5 s normalize ses -> (64, 32) float32."""
    x = np.pad(np.asarray(x, dtype=np.float32), (N_FFT // 2, N_FFT // 2))
    cerceveler = sliding_window_view(x, N_FFT)[::HOP][:N_FRAMES]
    spek = np.abs(np.fft.rfft(cerceveler * _WIN, axis=1)) ** 2   # (32, 257)
    return np.log(_FB @ spek.T + 1e-6).astype(np.float32)


def ozellik(akis, baslangic=0):
    return log_mel(kes_normalle(akis, baslangic))


def vurustan_ozellik(akis):
    """Ham pencere -> (log-mel, vuruş indeksi). Vuruş yoksa (None, None)."""
    i = vurus_bul(akis)
    if i is None:
        return None, None
    return ozellik(akis, max(i - ON_PAY, 0)), i
