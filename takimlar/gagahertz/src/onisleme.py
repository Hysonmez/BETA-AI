"""Ses ön işleme: eğitimde (PC) ve kartta AYNI fonksiyonlar. Yalnız Python standart kütüphanesi + numpy.

Kartta librosa/scipy/soundfile varsayılmaz: WAV `wave` modülüyle okunur.
"""
import wave

import numpy as np

ORNEKLEME_HIZI = 32_000
PENCERE_SANIYE = 5
PENCERE_ORNEK = ORNEKLEME_HIZI * PENCERE_SANIYE


def wav_oku(yol):
    """16-bit PCM mono WAV → float32 [-1, 1). Örnekleme hızı ORNEKLEME_HIZI olmalı."""
    with wave.open(str(yol), "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1 or w.getframerate() != ORNEKLEME_HIZI:
            raise ValueError(f"{yol}: {ORNEKLEME_HIZI} Hz, mono, 16-bit PCM bekleniyordu "
                             f"({w.getframerate()} Hz, {w.getnchannels()} kanal, {8 * w.getsampwidth()} bit)")
        ham = w.readframes(w.getnframes())
    return np.frombuffer(ham, dtype="<i2").astype(np.float32) / 32768.0


def sabit_uzunluk(ses, uzunluk=PENCERE_ORNEK):
    """Tek doldurma/kırpma kuralı: kısa ses SONUNA sıfır eklenerek, uzun ses sonundan kırpılarak
    tam `uzunluk` örneğe getirilir. Test klipleri, eğitim pencereleri ve kart girdisi hep buradan geçer."""
    ses = np.asarray(ses, dtype=np.float32)
    if len(ses) >= uzunluk:
        return ses[:uzunluk]
    return np.concatenate([ses, np.zeros(uzunluk - len(ses), dtype=np.float32)])


# --- Log-mel (öğrenci girdisi). Kartta CPU'da, eğitimde PC'de aynı kod. ---
NFFT = 1024                      # 32 ms
HOP = 640                        # 20 ms
MEL_SAYISI = 64
FMIN, FMAX = 150.0, 15_000.0     # kuş sesi bandı; 150 Hz altı çoğunlukla rüzgâr/tutuş gürültüsü
KARE_SAYISI = (PENCERE_ORNEK + NFFT - HOP - NFFT) // HOP + 1   # = 250
LOG_TABAN = 1e-10

_PENCERE = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)).astype(np.float32)  # periyodik Hann


def _hz_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filtreleri(mel_sayisi=MEL_SAYISI, fmin=FMIN, fmax=FMAX, nfft=NFFT, hiz=ORNEKLEME_HIZI):
    """[mel_sayisi, nfft//2+1] üçgen filtreler (HTK mel ölçeği, alan normalleştirmeli)."""
    frek = np.arange(nfft // 2 + 1) * hiz / nfft
    kenar = _mel_hz(np.linspace(_hz_mel(fmin), _hz_mel(fmax), mel_sayisi + 2))
    alt, orta, ust = kenar[:-2, None], kenar[1:-1, None], kenar[2:, None]
    f = np.maximum(0.0, np.minimum((frek - alt) / (orta - alt), (ust - frek) / (ust - orta)))
    return (f * (2.0 / (ust - alt))).astype(np.float32)


_FILTRE = mel_filtreleri()


def log_mel(ses):
    """5 sn ses [PENCERE_ORNEK] → doğal log mel gücü [MEL_SAYISI, KARE_SAYISI] float32.
    Sonuna NFFT-HOP sıfır eklenir; böylece kare sayısı PENCERE_ORNEK/HOP olur."""
    ses = sabit_uzunluk(ses)
    x = np.concatenate([ses, np.zeros(NFFT - HOP, dtype=np.float32)])
    kareler = np.lib.stride_tricks.as_strided(x, (KARE_SAYISI, NFFT), (x.strides[0] * HOP, x.strides[0]))
    guc = np.abs(np.fft.rfft(kareler * _PENCERE, axis=1)).astype(np.float32) ** 2
    return np.log(guc @ _FILTRE.T + LOG_TABAN).T.astype(np.float32)


DINAMIK_ARALIK = 18.0   # doğal log birimi (~78 dB): tepeden bu kadar aşağısı kırpılır (sıfır dolgu -23'e iner)
OLCEK = 1.0 / 3.0       # pencere içi std ~2,9 (eğitim verisi) → ~1


def ozellik(lm):
    """Log-mel → öğrenci girdisi. Kazançtan bağımsız: pencere ortalaması çıkarılır (log alanında kazanç
    toplamsal sabittir). Eğitimde aynı işlem torch ile training/ogrenci/egit.py'de (ozellik_torch) yapılır."""
    lm = np.maximum(lm, lm.max() - DINAMIK_ARALIK)
    return ((lm - lm.mean()) * OLCEK).astype(np.float32)


def girdi(ses):
    """Ham ses → [1, 1, MEL_SAYISI, KARE_SAYISI] model girdisi."""
    return ozellik(log_mel(ses))[None, None]
