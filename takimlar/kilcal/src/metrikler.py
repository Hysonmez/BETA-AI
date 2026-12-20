"""Anomali metrikleri, yalnız numpy (kartta scikit-learn gerekmez).

- goruntu_auroc: görüntü düzeyi AUROC (ana metrik), Mann-Whitney U ile kesin hesap, eşitlikler ortalama sıra.
- piksel_auroc: piksel düzeyi AUROC, 4096 kutulu histogramla (yaklaşık; fark <1e-3).
- aupro: per-region overlap eğrisinin FPR<=0.3 altındaki alanı / 0.3 (MVTec/VisA standardı), histogramla.
Maskelerde 0 = normal, 1 = kusur, 255 = yok say.
"""
from __future__ import annotations

import numpy as np

KUTU = 4096


def _sira(x: np.ndarray) -> np.ndarray:
    sirala = np.argsort(x, kind="mergesort")
    ters = np.empty_like(sirala); ters[sirala] = np.arange(len(x))
    xs = x[sirala]
    yeni = np.r_[True, xs[1:] != xs[:-1]]
    yogun = yeni.cumsum()[ters]
    say = np.r_[np.nonzero(yeni)[0], len(yeni)]
    return 0.5 * (say[yogun] + say[yogun - 1] + 1)


def goruntu_auroc(skor, etiket) -> float:
    skor = np.asarray(skor, np.float64); y = np.asarray(etiket).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _sira(skor)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _kutular(haritalar, maskeler):
    gecerli = [h[m != 255] for h, m in zip(haritalar, maskeler)]
    tum = np.concatenate([g.ravel() for g in gecerli])
    lo, hi = float(tum.min()), float(tum.max())
    if hi <= lo:
        hi = lo + 1e-6
    return np.linspace(lo, hi, KUTU + 1)


def piksel_auroc(haritalar, maskeler, kenar=None) -> float:
    kenar = _kutular(haritalar, maskeler) if kenar is None else kenar
    poz = np.zeros(KUTU); neg = np.zeros(KUTU)
    for h, m in zip(haritalar, maskeler):
        poz += np.histogram(h[m == 1], kenar)[0]
        neg += np.histogram(h[m == 0], kenar)[0]
    if poz.sum() == 0 or neg.sum() == 0:
        return float("nan")
    tpr = np.r_[0, np.cumsum(poz[::-1]) / poz.sum()]
    fpr = np.r_[0, np.cumsum(neg[::-1]) / neg.sum()]
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


def _etiketle(m: np.ndarray):
    """Bağlı bileşenler (8-komşu). scipy / OpenCV varsa onları, yoksa saf Python BFS kullanır."""
    try:
        from scipy import ndimage
        return ndimage.label(m, structure=np.ones((3, 3)))
    except ImportError:
        pass
    try:
        import cv2
        n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
        return lab, n - 1
    except ImportError:
        pass
    lab = np.zeros(m.shape, np.int32); n = 0
    h, w = m.shape
    for y0, x0 in zip(*np.nonzero(m)):
        if lab[y0, x0]:
            continue
        n += 1; yigin = [(y0, x0)]; lab[y0, x0] = n
        while yigin:
            y, x = yigin.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and m[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = n; yigin.append((yy, xx))
    return lab, n


def aupro(haritalar, maskeler, fpr_sinir: float = 0.3, kenar=None) -> float:
    kenar = _kutular(haritalar, maskeler) if kenar is None else kenar
    neg = np.zeros(KUTU)
    bolge_kapsama = []
    for h, m in zip(haritalar, maskeler):
        neg += np.histogram(h[m == 0], kenar)[0]
        if (m == 1).any():
            lab, n = _etiketle(m == 1)
            for k in range(1, n + 1):
                b = np.histogram(h[lab == k], kenar)[0]
                bolge_kapsama.append(np.cumsum(b[::-1]) / b.sum())
    if not bolge_kapsama or neg.sum() == 0:
        return float("nan")
    pro = np.r_[0, np.mean(bolge_kapsama, axis=0)]
    fpr = np.r_[0, np.cumsum(neg[::-1]) / neg.sum()]
    pro_s = np.interp(fpr_sinir, fpr, pro)
    secim = fpr <= fpr_sinir
    x = np.r_[fpr[secim], fpr_sinir]; y = np.r_[pro[secim], pro_s]
    alan = np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x)
    return float(alan / fpr_sinir)


def hepsi(skorlar, etiketler, haritalar, maskeler) -> dict:
    kenar = _kutular(haritalar, maskeler)
    return {
        "goruntu_auroc": goruntu_auroc(skorlar, etiketler),
        "piksel_auroc": piksel_auroc(haritalar, maskeler, kenar),
        "aupro_0.3": aupro(haritalar, maskeler, 0.3, kenar),
    }


if __name__ == "__main__":  # öz sınama
    rng = np.random.default_rng(0)
    assert abs(goruntu_auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) - 0.75) < 1e-9
    assert goruntu_auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    m = np.zeros((64, 64), np.uint8); m[10:20, 10:20] = 1; m[40:45, 40:50] = 1
    mukemmel = m.astype(float) + rng.normal(0, 0.01, m.shape)
    rastgele = rng.random(m.shape)
    print("mükemmel", hepsi([1, 0], [1, 0], [mukemmel, rastgele * 0], [m, np.zeros_like(m)]))
    print("rastgele", hepsi([0.5, 0.5], [1, 0], [rastgele, rng.random(m.shape)], [m, np.zeros_like(m)]))
