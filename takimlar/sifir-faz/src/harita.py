"""Hücre kararı: o hücreye yapılan vuruşların çoğunluk oyu (teknisyenlerin yöntemiyle aynı)."""
import numpy as np


def hucre_karari(olasiliklar):
    """olasiliklar: (vuruş, 3) -> (sınıf, güven). Eşitlikte hasarlı sınıf seçilir (kaçırmak daha pahalı)."""
    o = np.asarray(olasiliklar)
    secim = o.argmax(axis=1)
    oy = np.bincount(secim, minlength=3).astype(float)
    oy += o.mean(axis=0) * 1e-3          # eşitlik bozucu: ortalama olasılık
    oy[1:] += 1e-6                        # sonra hasar lehine
    c = int(np.argmax(oy))
    return c, float(o[secim == c, c].mean()) if (secim == c).any() else float(o[:, c].mean())


def harita_dogrulugu(tahmin, gercek):
    """Belirsiz (-1) ve taranmamış (-1) hücreler hariç örtüşme oranı."""
    m = (gercek >= 0) & (tahmin >= 0)
    return float((tahmin[m] == gercek[m]).mean()) if m.any() else None
