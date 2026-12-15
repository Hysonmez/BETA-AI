"""Yalnızca numpy ile sınıflandırma metrikleri (kartta scikit-learn gerekmez).

auroc(): Mann–Whitney U istatistiğiyle, eşit skorlarda ortalama sıra kullanarak hesaplanır;
sklearn.metrics.roc_auc_score ile aynı sonucu verir.
"""

from __future__ import annotations

import numpy as np


def _hazirla(etiketler, skorlar) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(etiketler).astype(bool).ravel()
    s = np.asarray(skorlar, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError("etiket ve skor sayısı farklı")
    if y.all() or not y.any():
        raise ValueError("AUROC için hem pozitif (kusurlu) hem negatif (sağlam) örnek gerekli")
    return y, s


def auroc(etiketler, skorlar) -> float:
    """Görüntü düzeyi ROC eğrisi altındaki alan (1 = kusurlu, yüksek skor = daha kusurlu)."""
    y, s = _hazirla(etiketler, skorlar)
    _, ters, sayim = np.unique(s, return_inverse=True, return_counts=True)
    ortalama_sira = np.cumsum(sayim) - (sayim - 1) / 2.0  # 1'den başlayan, eşitlerde ortalama sıra
    siralar = ortalama_sira[ters]
    n_poz, n_neg = int(y.sum()), int((~y).sum())
    return float((siralar[y].sum() - n_poz * (n_poz + 1) / 2.0) / (n_poz * n_neg))


def ortalama_kesinlik(etiketler, skorlar) -> float:
    """Average precision (PR eğrisi altındaki alan, adım toplamı; sklearn ile aynı tanım)."""
    y, s = _hazirla(etiketler, skorlar)
    sira = np.argsort(-s, kind="mergesort")
    y, s = y[sira], s[sira]
    farkli = np.r_[np.where(np.diff(s))[0], y.size - 1]  # eşit skorları tek eşikte topla
    tp = np.cumsum(y)[farkli]
    fp = (farkli + 1) - tp
    kesinlik = tp / (tp + fp)
    duyarlilik = tp / y.sum()
    onceki = np.r_[0.0, duyarlilik[:-1]]
    return float(np.sum((duyarlilik - onceki) * kesinlik))


def esik_metrikleri(etiketler, skorlar, esik: float) -> dict:
    """Verilen eşikte (skor > eşik → kusurlu) karışıklık matrisi ve türev metrikler."""
    y, s = _hazirla(etiketler, skorlar)
    tahmin = s > esik
    tp = int(np.sum(tahmin & y))
    fp = int(np.sum(tahmin & ~y))
    fn = int(np.sum(~tahmin & y))
    tn = int(np.sum(~tahmin & ~y))
    kesinlik = tp / (tp + fp) if tp + fp else 0.0
    duyarlilik = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik) if kesinlik + duyarlilik else 0.0
    return {
        "precision": kesinlik,
        "recall": duyarlilik,
        "f1": f1,
        "dogruluk": (tp + tn) / y.size,
        "yanlis_alarm_orani": fp / (fp + tn) if fp + tn else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def en_iyi_f1(etiketler, skorlar) -> tuple[float, float]:
    """Test setine bakılarak seçilen en iyi eşikteki F1 (iyimser üst sınır; yalnızca bilgi amaçlı raporlanır)."""
    y, s = _hazirla(etiketler, skorlar)
    en_iyi = (0.0, float(s.min()))
    for esik in np.unique(s):
        f1 = esik_metrikleri(y, s, float(esik) - 1e-12)["f1"]
        if f1 > en_iyi[0]:
            en_iyi = (f1, float(esik))
    return en_iyi
