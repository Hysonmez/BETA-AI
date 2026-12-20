import numpy as np

from veri import SINIFLAR


def karisiklik(y, p, k=3):
    m = np.zeros((k, k), dtype=int)
    np.add.at(m, (np.asarray(y), np.asarray(p)), 1)
    return m


def rapor(y, p):
    """Makro F1 (ana metrik), sınıf F1'leri, hasar recall'ı, doğruluk, karışıklık matrisi."""
    y, p = np.asarray(y), np.asarray(p)
    f1 = {}
    for c, ad in enumerate(SINIFLAR):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        f1[ad] = round(2 * tp / max(2 * tp + fp + fn, 1), 4)
    hasar = y > 0
    return {
        "makro_f1": round(float(np.mean(list(f1.values()))), 4),
        "sinif_f1": f1,
        "hasar_recall": round(float((p[hasar] > 0).mean()), 4) if hasar.any() else None,
        "dogruluk": round(float((y == p).mean()), 4) if len(y) else None,
        "karisiklik_matrisi": karisiklik(y, p).tolist(),   # satır: gerçek, sütun: tahmin
    }
