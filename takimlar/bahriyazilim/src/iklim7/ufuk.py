"""30 ve 60 saniye sonrası için doğrudan tahmin."""
import math
from statistics import median, fmean
from .iklim import PENCERE

ADIM = (30, 60)
OLCEK = (0.05, 0.08)
YONTEM = ("ridge", "cnn", "lstm")


def hazirla(pencere):
    if len(pencere) != PENCERE:
        raise ValueError("10 ölçüm gerekiyor")
    merkez = [median(v) for v in zip(*pencere[-5:])]
    x = [[max(-3., min(3., (a-b)/s)) for a,b,s in zip(r, merkez, OLCEK)]
         for r in pencere]
    return merkez, x


def dogrusal(x, w, b):
    sonuc = b.copy()
    for v, satir in zip(x, w):
        for i, katsayi in enumerate(satir):
            sonuc[i] += katsayi*v
    return sonuc


def hesap(ad, p, x):
    if ad == "ridge":
        gizli = [v for r in x for v in r]
    elif ad == "cnn":
        ara = [dogrusal([v for r in x[i:i+3] for v in r], p["w"], p["b"])
               for i in range(len(x)-2)]
        gizli = [fmean(max(0., t) for t in kanal) for kanal in zip(*ara)]
    elif ad == "lstm":
        n = len(p["b"]) // 4
        gizli, durum = [0.]*n, [0.]*n
        for r in x:
            z = dogrusal(r+gizli, p["w"], p["b"])
            g = [1/(1+math.exp(-v)) for v in z[:3*n]]
            for k in range(n):
                durum[k] = g[k+n]*durum[k]+g[k]*math.tanh(z[k+3*n])
                gizli[k] = g[k+2*n]*math.tanh(durum[k])
    else:
        raise ValueError("Bilinmeyen yöntem")
    return dogrusal(gizli, p["c"], p["d"])


def uzun(model, pencere, yontem=None, cnn=None):
    merkez, x = hazirla(pencere)
    sec = [yontem]*4 if yontem else model["secim"]
    # Eğitim ve ağırlık denetimi referans Python hesabını kullanır.
    cikti = {ad: cnn(x) if ad == "cnn" and cnn is not None
             else hesap(ad, model["aglar"][ad], x) for ad in set(sec)}
    return tuple(merkez[j%2]+OLCEK[j%2]*cikti[ad][j] for j,ad in enumerate(sec))
