"""Kart ve eğitim tarafının ortak kodu: pencere okuma, ön işleme, metrikler.

Yalnızca numpy kullanır (kartta numpy < 2 ile çalışır). Eğitim betikleri de bu dosyayı içe aktarır; böylece
eğitimde ve kartta aynı ön işleme uygulanır.

Model girdisi: (1, 4, 1, 1000) float32
  kanal 0-2: ivmeölçer x, y, z; 1 s pencere, 1000 örneğe yeniden örneklenmiş, eksen başına ortalaması çıkarılmış,
             10 m/s^2'ye bölünmüş
  kanal 3:   gaz kodu (gaz_yuzde - 40) / 10, pencere boyunca sabit
Çıktı: (1, 1) logit; logit > 0 ise "arizali".
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

FS_MODEL = 1000          # Hz, modelin gördüğü örnekleme hızı
L = 1000                 # pencere uzunluğu (örnek), 1 s
OLCEK = 10.0             # m/s^2
GAZ_MERKEZ, GAZ_ADIM = 40.0, 10.0
SINIFLAR = ("saglam", "arizali")


def gaz_kodu(gaz_yuzde: float) -> float:
    return (float(gaz_yuzde) - GAZ_MERKEZ) / GAZ_ADIM


def yeniden_ornekle(x: np.ndarray, n_cikis: int = L) -> np.ndarray:
    """(N, k) pencereyi Fourier yoluyla n_cikis örneğe getirir (pencere uzunluğu 1 s olduğu için hız = n_cikis Hz).

    Ortalaması çıkarılmış pencerede çalışır; N > n_cikis ise yeni Nyquist üstündeki bileşenler atılır (alçak geçiren
    süzgeç gibi davranır), N < n_cikis ise spektrum sıfırla uzatılır.
    """
    n = x.shape[0]
    if n == n_cikis:
        return x.astype(np.float64, copy=True)
    X = np.fft.rfft(x, axis=0)
    m = n_cikis // 2 + 1
    Y = np.zeros((m, x.shape[1]), dtype=complex)
    k = min(m, X.shape[0])
    Y[:k] = X[:k]
    if n_cikis % 2 == 0 and k == m:          # yeni Nyquist bileşeni gerçel kalmalı
        Y[m - 1] = Y[m - 1].real
    return np.fft.irfft(Y, n=n_cikis, axis=0) * (n_cikis / n)


def hazirla(acc: np.ndarray, gaz_yuzde: float) -> np.ndarray:
    """(N, 3) ivme penceresi (m/s^2, yaklaşık 1 s) -> (1, 4, 1, L) float32 model girdisi."""
    a = np.asarray(acc, dtype=np.float64)
    a = a - a.mean(axis=0)
    a = yeniden_ornekle(a, L) / OLCEK
    a = a - a.mean(axis=0)
    girdi = np.empty((1, 4, 1, L), dtype=np.float32)
    girdi[0, :3, 0, :] = a.T
    girdi[0, 3, 0, :] = gaz_kodu(gaz_yuzde)
    return girdi


# ------------------------------------------------------------------ test-seti pencere dosyaları
PENCERE_BASLIGI = ["t_s", "ax", "ay", "az", "gaz_yuzde"]


def pencere_yaz(yol: Path, t: np.ndarray, acc: np.ndarray, gaz_yuzde: float) -> None:
    """Bir pencereyi CSV olarak yazar: t_s (pencere başından saniye), ax, ay, az (m/s^2), gaz_yuzde."""
    t = np.asarray(t, dtype=np.float64)
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(PENCERE_BASLIGI)
        for ti, (x, y, z) in zip(t - t[0], acc):
            w.writerow([f"{ti:.6f}", f"{x:.4f}", f"{y:.4f}", f"{z:.4f}", f"{gaz_yuzde:g}"])


def pencere_oku(yol: Path):
    """CSV penceresini okur: (t (N,), acc (N, 3), gaz_yuzde)."""
    v = np.loadtxt(yol, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    return v[:, 0], v[:, 1:4], float(v[0, 4])


# ------------------------------------------------------------------ metrikler
def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney U ile ROC eğrisi altındaki alan (eşit skorlar yarım sayılır)."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    sira = np.argsort(s, kind="mergesort")
    rank = np.empty(len(s), dtype=np.float64)
    ss = s[sira]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        rank[sira[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((rank[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def ikili_metrikler(y: np.ndarray, skor: np.ndarray, esik: float = 0.0) -> dict:
    """y: 1 = arizali. skor: logit. Dengeli doğruluk, duyarlılık, yanlış alarm oranı, F1, AUROC."""
    y = np.asarray(y).astype(int)
    tahmin = (np.asarray(skor) > esik).astype(int)
    tp = int(((tahmin == 1) & (y == 1)).sum())
    tn = int(((tahmin == 0) & (y == 0)).sum())
    fp = int(((tahmin == 1) & (y == 0)).sum())
    fn = int(((tahmin == 0) & (y == 1)).sum())
    duy = tp / (tp + fn) if tp + fn else float("nan")
    ozg = tn / (tn + fp) if tn + fp else float("nan")
    kes = tp / (tp + fp) if tp + fp else float("nan")
    return {
        "dengeli_dogruluk": (duy + ozg) / 2.0,
        "dogruluk": (tp + tn) / max(len(y), 1),
        "duyarlilik": duy,
        "yanlis_alarm": 1.0 - ozg if ozg == ozg else float("nan"),
        "f1": 2 * kes * duy / (kes + duy) if (kes + duy) and kes == kes else float("nan"),
        "auroc": auroc(y, skor),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def model_bilgisi(model_dizini: Path) -> dict:
    return json.loads((Path(model_dizini) / "model.json").read_text(encoding="utf-8"))
