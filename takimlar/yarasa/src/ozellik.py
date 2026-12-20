"""Log-mel öznitelik çıkarımı, yalnızca numpy ile.

Kartın referans imajında numpy var ama scipy yok; değerlendirme venv'ine ek pip
paketi sokmak riskli olduğu için ön ucun tamamı numpy üzerine yazıldı.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

EPS = 1e-10


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


@lru_cache(maxsize=8)
def mel_filtresi(sample_rate: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """Üçgen mel filtre bankası, boyut (n_mels, n_fft // 2 + 1)."""
    bantlar = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz = _mel_to_hz(bantlar)
    bins = np.floor((n_fft + 1) * hz / sample_rate).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)

    filtre = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        sol, orta, sag = bins[i], bins[i + 1], bins[i + 2]
        if orta > sol:
            filtre[i, sol:orta] = np.linspace(0.0, 1.0, orta - sol, endpoint=False)
        if sag > orta:
            filtre[i, orta:sag] = np.linspace(1.0, 0.0, sag - orta, endpoint=False)
    return filtre


def stft(x: np.ndarray, n_fft: int = 512, hop: int = 160, win: int = 400) -> np.ndarray:
    """Tek boyutlu sinyalin güç spektrogramı, boyut (n_fft // 2 + 1, kare)."""
    x = np.asarray(x, dtype=np.float32)
    if x.size < win:
        x = np.pad(x, (0, win - x.size))
    kare = np.hanning(win).astype(np.float32)
    kare_sayisi = 1 + (x.size - win) // hop
    indeks = np.arange(win)[None, :] + hop * np.arange(kare_sayisi)[:, None]
    cerceveler = x[indeks] * kare
    spektrum = np.fft.rfft(cerceveler, n=n_fft, axis=1)
    return (np.abs(spektrum) ** 2).T.astype(np.float32)


def log_mel(
    x: np.ndarray,
    sample_rate: int = 16000,
    n_mels: int = 64,
    n_fft: int = 512,
    hop: int = 160,
    win: int = 400,
    fmin: float = 50.0,
    fmax: float = 7600.0,
    normalize: bool = True,
) -> np.ndarray:
    """Log-mel spektrogram, boyut (n_mels, kare).

    `normalize=False` ham log-mel döndürür; eğitim hattı artırmayı (gain, gürültü,
    mesafe) bu ham değer üzerinde yapıp normalizasyonu en son uygular. Çıkarımda
    varsayılan normalize=True kullanılır ve sonuç aynı olur.
    """
    guc = stft(x, n_fft=n_fft, hop=hop, win=win)
    filtre = mel_filtresi(sample_rate, n_fft, n_mels, fmin, fmax)
    mel = filtre @ guc
    kayit = np.log(mel + EPS)
    if not normalize:
        return kayit.astype(np.float32)
    return ((kayit - kayit.mean()) / (kayit.std() + EPS)).astype(np.float32)


def karele(ozellik: np.ndarray, kare_sayisi: int = 128) -> np.ndarray:
    """Zaman eksenini sabit kare sayısına kırp ya da kenardan doldur."""
    if ozellik.shape[1] >= kare_sayisi:
        basla = (ozellik.shape[1] - kare_sayisi) // 2
        return ozellik[:, basla:basla + kare_sayisi]
    eksik = kare_sayisi - ozellik.shape[1]
    return np.pad(ozellik, ((0, 0), (0, eksik)), mode="edge")


def indir(x: np.ndarray, sr_in: int, sr_out: int = 16000) -> np.ndarray:
    """Tam sayı katı indirmede kısa anti-alias FIR, aksi hâlde interpolasyon."""
    x = np.asarray(x, dtype=np.float32)
    if sr_in == sr_out:
        return x
    if sr_in % sr_out == 0:
        faktor = sr_in // sr_out
        taps = _alcak_gecirgen(faktor)
        return np.convolve(x, taps, mode="same")[::faktor].astype(np.float32)
    sure = int(round(x.size * sr_out / sr_in))
    eski = np.linspace(0.0, 1.0, x.size, endpoint=False)
    yeni = np.linspace(0.0, 1.0, sure, endpoint=False)
    return np.interp(yeni, eski, x).astype(np.float32)


@lru_cache(maxsize=8)
def _alcak_gecirgen(faktor: int, taps: int = 127) -> np.ndarray:
    """Yeni Nyquist'te pencereleştirilmiş sinc alçak geçiren; DC kazancı 1'e normalize."""
    n = np.arange(taps) - (taps - 1) / 2.0
    kesim = 0.45 / faktor
    h = np.sinc(2 * kesim * n) * np.hamming(taps)
    return (h / h.sum()).astype(np.float32)
