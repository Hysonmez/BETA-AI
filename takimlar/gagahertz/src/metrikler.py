"""Değerlendirme metrikleri: yalnız numpy (kartta sklearn/scipy varsayılmaz).

olasilik: [N, C] sınıf olasılıkları (satır toplamı 1 olması gerekmez), etiket: [N] tamsayı sınıf indeksi.
"""
import numpy as np


def _sira(x):
    """Eşitlere ortalama sıra veren 1 tabanlı sıralama (Mann–Whitney U için)."""
    sirala = np.argsort(x, kind="mergesort")
    xs = x[sirala]
    sira = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        sira[sirala[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return sira


def roc_auc(skor, pozitif):
    """İkili ROC AUC (Mann–Whitney U). Pozitif ya da negatif yoksa NaN."""
    pozitif = np.asarray(pozitif, dtype=bool)
    n_poz, n_neg = int(pozitif.sum()), int((~pozitif).sum())
    if n_poz == 0 or n_neg == 0:
        return float("nan")
    sira = _sira(np.asarray(skor, dtype=np.float64))
    return float((sira[pozitif].sum() - n_poz * (n_poz + 1) / 2.0) / (n_poz * n_neg))


def makro_roc_auc(olasilik, etiket):
    """Sınıf bazında bire-karşı-hepsi ROC AUC ortalaması; test setinde pozitifi olmayan sınıflar atlanır."""
    degerler = [roc_auc(olasilik[:, c], etiket == c) for c in range(olasilik.shape[1])]
    degerler = [d for d in degerler if not np.isnan(d)]
    return float(np.mean(degerler)) if degerler else float("nan")


def top1_dogruluk(olasilik, etiket):
    return float(np.mean(np.argmax(olasilik, axis=1) == etiket))


def makro_f1(olasilik, etiket):
    """Tek etiketli (argmax) makro F1; test setinde pozitifi olmayan sınıflar atlanır."""
    tahmin = np.argmax(olasilik, axis=1)
    f1 = []
    for c in np.unique(etiket):
        dp = np.sum((tahmin == c) & (etiket == c))
        yp = np.sum((tahmin == c) & (etiket != c))
        yn = np.sum((tahmin != c) & (etiket == c))
        f1.append(2 * dp / (2 * dp + yp + yn) if dp + yp + yn else 0.0)
    return float(np.mean(f1))


def hepsi(olasilik, etiket):
    return {"makro_roc_auc": makro_roc_auc(olasilik, etiket),
            "top1_dogruluk": top1_dogruluk(olasilik, etiket),
            "makro_f1": makro_f1(olasilik, etiket)}
