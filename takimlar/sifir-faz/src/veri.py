"""Dosya adları, WAV okuma/yazma ve hasar haritası CSV'leri (yalnızca standart kütüphane + NumPy).

Kayıt adı:   p{panel}_{satir}{sutun}_{vurus:02d}.wav   örn. p3_47_12.wav  (satır 4, sütun 7, 12. vuruş)
Hasar haritası: 6 satır x 6 sütun CSV, her hücre bir kod:
    S = sağlam, D = delaminasyon, B = darbe hasarı, ? = belirsiz (hasar sınırı; eğitimden çıkarılır)
"""
import csv
import os
import re
import wave

import numpy as np

SR = 16000
SINIFLAR = ["saglam", "delaminasyon", "darbe"]
KOD = {"S": 0, "D": 1, "B": 2, "?": -1}
KOD_TERS = {v: k for k, v in KOD.items()}
IZGARA = 6          # 200 × 200 panel, 30 mm hücre (mekanik/README.md)
_AD = re.compile(r"p(\d+)_(\d)(\d)_(\d+)\.wav$", re.IGNORECASE)


def ad(panel, satir, sutun, vurus):
    return f"p{panel}_{satir}{sutun}_{vurus:02d}.wav"


def coz(dosya):
    """Dosya adından (panel, satır, sütun, vuruş); uymazsa None."""
    m = _AD.search(os.path.basename(dosya))
    return tuple(int(g) for g in m.groups()) if m else None


def yeniden_ornekle(x, sr, hedef=SR):
    """FFT ile yeniden örnekleme (alçak geçiren süzgeç içerir, örtüşme yapmaz)."""
    if sr == hedef:
        return x.astype(np.float32)
    n = int(round(len(x) * hedef / sr))
    X = np.fft.rfft(x)
    Y = np.zeros(n // 2 + 1, dtype=complex)
    k = min(len(Y), len(X))
    Y[:k] = X[:k]
    return (np.fft.irfft(Y, n) * n / len(x)).astype(np.float32)


def oku(yol):
    """16-bit PCM WAV -> 16 kHz mono float32 [-1, 1]."""
    with wave.open(yol) as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{yol}: yalnızca 16-bit PCM desteklenir")
        kanal, sr = w.getnchannels(), w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    if kanal > 1:
        x = x.reshape(-1, kanal).mean(axis=1)
    return yeniden_ornekle(x, sr)


def yaz(yol, x, sr=SR):
    os.makedirs(os.path.dirname(os.path.abspath(yol)), exist_ok=True)
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(yol, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def harita_oku(yol):
    """Hasar haritası CSV -> (8, 8) int dizisi (-1 belirsiz)."""
    with open(yol, encoding="utf-8") as f:
        satirlar = [[h.strip().upper() for h in r] for r in csv.reader(f) if r and not r[0].startswith("#")]
    if len(satirlar) != IZGARA or any(len(r) != IZGARA for r in satirlar):
        raise ValueError(f"{yol}: {IZGARA} x {IZGARA} olmalı")
    return np.array([[KOD[h] for h in r] for r in satirlar], dtype=int)


def harita_yaz(yol, harita):
    os.makedirs(os.path.dirname(os.path.abspath(yol)), exist_ok=True)
    with open(yol, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([[KOD_TERS[int(v)] for v in r] for r in harita])
