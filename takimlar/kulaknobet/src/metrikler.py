"""Classification metrics in pure NumPy (shared by training and evaluation; no sklearn on the board)."""
from __future__ import annotations

import math

import numpy as np


def softmax(logit: np.ndarray) -> np.ndarray:
    z = np.asarray(logit, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def karisiklik(y: np.ndarray, tahmin: np.ndarray) -> dict:
    """Binary confusion counts with positive class = 1 (drone)."""
    y = np.asarray(y).astype(bool)
    t = np.asarray(tahmin).astype(bool)
    return {"tp": int(np.sum(y & t)), "fp": int(np.sum(~y & t)),
            "tn": int(np.sum(~y & ~t)), "fn": int(np.sum(y & ~t))}


def _bol(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def ozet_metrikler(y: np.ndarray, skor: np.ndarray, esik: float) -> dict:
    """Window-level metrics at a fixed threshold on the drone probability."""
    y = np.asarray(y).astype(int)
    skor = np.asarray(skor, dtype=np.float64)
    k = karisiklik(y, skor >= esik)
    kesinlik = _bol(k["tp"], k["tp"] + k["fp"])
    duyarlilik = _bol(k["tp"], k["tp"] + k["fn"])
    ozgulluk = _bol(k["tn"], k["tn"] + k["fp"])
    f1 = _bol(2 * kesinlik * duyarlilik, kesinlik + duyarlilik)
    return {
        "f1": f1, "kesinlik": kesinlik, "duyarlilik": duyarlilik, "ozgulluk": ozgulluk,
        "dengeli_dogruluk": 0.5 * (duyarlilik + ozgulluk),
        "yanlis_pozitif_orani": _bol(k["fp"], k["fp"] + k["tn"]),
        "roc_auc": roc_auc(y, skor), "pr_auc": pr_auc(y, skor), **k,
    }


def _rank_ortalama(a: np.ndarray) -> np.ndarray:
    """1-based ranks with ties averaged."""
    sira = np.argsort(a, kind="mergesort")
    a_sirali = a[sira]
    rank = np.empty(len(a), dtype=np.float64)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a_sirali[j + 1] == a_sirali[i]:
            j += 1
        rank[sira[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return rank


def roc_auc(y: np.ndarray, skor: np.ndarray) -> float:
    """Mann-Whitney AUC; 0.0 if only one class is present (keeps sonuc.json numeric)."""
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0
    r = _rank_ortalama(np.asarray(skor, dtype=np.float64))
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc(y: np.ndarray, skor: np.ndarray) -> float:
    """Average precision (step-wise, as sklearn.average_precision_score); 0.0 without positives."""
    y = np.asarray(y).astype(bool)
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    skor = np.asarray(skor, dtype=np.float64)
    sira = np.argsort(-skor, kind="mergesort")
    s, ys = skor[sira], y[sira]
    tp = np.cumsum(ys)
    fp = np.cumsum(~ys)
    son = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]   # last index of each distinct threshold
    tp, fp = tp[son], fp[son]
    kes = tp / (tp + fp)
    duy = tp / n_pos
    onceki = np.r_[0.0, duy[:-1]]
    return float(np.sum((duy - onceki) * kes))


def fa_butcesi_esigi(y: np.ndarray, skor: np.ndarray, butce: float) -> float:
    """Smallest threshold whose false-positive rate on negatives is <= butce (predict drone if p >= threshold)."""
    y = np.asarray(y).astype(bool)
    neg = np.sort(np.asarray(skor, dtype=np.float64)[~y])[::-1]
    if len(neg) == 0:
        return 0.5
    izin = int(math.floor(butce * len(neg)))
    if izin >= len(neg):
        return float(neg[-1])
    return float(np.nextafter(neg[izin], np.inf))


def kaynak_esigi(y: np.ndarray, skor: np.ndarray, kaynak, butce: float, en_az_negatif: int = 100) -> tuple[float, dict]:
    """Source-aware threshold: the smallest threshold that keeps the FPR of EVERY source with >= en_az_negatif
    negatives within butce (worst source decides), never below the pooled budget threshold.
    A big easy source (e.g. FSD50K) can then no longer hide a hard one (e.g. one recording site).
    Returns (threshold, {source: per-source budget threshold})."""
    y = np.asarray(y).astype(bool)
    skor = np.asarray(skor, dtype=np.float64)
    kaynak = np.asarray(kaynak)
    esik = fa_butcesi_esigi(y, skor, butce)
    detay = {}
    for s in sorted(set(kaynak.tolist())):
        i = kaynak == s
        if int((~y[i]).sum()) >= en_az_negatif:
            detay[s] = fa_butcesi_esigi(y[i], skor[i], butce)
            esik = max(esik, detay[s])
    return float(esik), detay


def kaynak_raporu(y: np.ndarray, skor: np.ndarray, kaynak, esik: float) -> dict:
    """Per-source check at a threshold: negatives / FPR and positives / recall (sensitivity)."""
    y = np.asarray(y).astype(bool)
    skor = np.asarray(skor, dtype=np.float64)
    kaynak = np.asarray(kaynak)
    rapor = {}
    for s in sorted(set(kaynak.tolist())):
        i = kaynak == s
        neg, pos = skor[i & ~y], skor[i & y]
        rapor[s] = {"n_neg": int(len(neg)), "fpr": round(float((neg >= esik).mean()), 4) if len(neg) else None,
                    "n_pos": int(len(pos)), "duyarlilik": round(float((pos >= esik).mean()), 4) if len(pos) else None}
    return rapor


def kosinus(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    pay = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / pay if pay else 0.0
