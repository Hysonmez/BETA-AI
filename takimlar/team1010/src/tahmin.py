"""CPU çıkarımı. Yalnızca geçmişe erişir; dosya, saat ve etiket okumaz."""

from math import fsum, isfinite


def gecerli(kayit):
    temp, rh = kayit
    return isfinite(temp) and -40 <= temp <= 125 and isfinite(rh) and 0 <= rh <= 100


def egim(dizi):
    """Eşit aralıklı örneklerde en küçük kareler eğimi, birim/saniye."""
    n = len(dizi)
    merkez = (n - 1) / 2
    return fsum((i - merkez) * x for i, x in enumerate(dizi)) * 12 / (n * (n*n - 1))


def ozellik(gecmis):
    if len(gecmis) != 60 or not all(map(gecerli, gecmis)):
        raise ValueError("60 geçerli sıcaklık/nem çifti gerekli.")
    sonuc = []
    for dizi in zip(*gecmis):
        son = dizi[-1]
        sonuc.extend((son, son - fsum(dizi[-10:]) / 10,
                      son - dizi[-6], son - dizi[-16], son - dizi[-31], son - dizi[0],
                      egim(dizi[-10:]), egim(dizi[-30:]), egim(dizi), max(dizi) - min(dizi)))
    return sonuc


def basitler(gecmis, ufuk=30):
    rh = [v for _, v in gecmis]
    return {"son": rh[-1], "ortalama10": fsum(rh[-10:]) / 10,
            "trend30": fsum(rh[-30:]) / 30 + (14.5 + ufuk) * egim(rh[-30:])}


def fark(model, x):
    if "katsayi" in model:
        return model["sabit"] + fsum(a * b for a, b in zip(model["katsayi"], x, strict=True))
    toplam = model["sabit"]
    for agac in model["agaclar"]:
        dugum = agac[0]
        while isinstance(dugum, list):
            j, esik, sol, sag = dugum
            dugum = agac[sol if x[j] <= esik else sag]
        toplam += dugum
    return toplam


def cikar(gecmis, modeller):
    """Her ufuk doğrudan aynı geçmişten hesaplanır. Özellikler uyarılara da gider."""
    x = ozellik(gecmis)
    return x, tuple(gecmis[-1][1] + fark(model, x) for model in modeller)
