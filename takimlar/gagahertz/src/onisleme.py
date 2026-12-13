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
