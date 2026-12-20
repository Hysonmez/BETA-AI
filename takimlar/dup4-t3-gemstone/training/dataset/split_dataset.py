"""Oturum bazlı 70/10/20 ayrımı. Aynı oturum iki gruba girmez. Görüntü üretmez."""


ORANLAR = (("train", 70), ("val", 10), ("test", 20))
GRUPLAR = ("train", "val", "test")


def hedefler(oturum_sayisi):
    """Hamilton paylaştırma. Sonuç oturum sayısıdır, görüntü sayısı değildir."""
    if oturum_sayisi < 0:
        raise ValueError("oturum sayısı negatif olamaz")
    ham = {ad: oturum_sayisi * pay / 100 for ad, pay in ORANLAR}
    taban = {ad: int(ham[ad]) for ad, _pay in ORANLAR}
    kalan = oturum_sayisi - sum(taban.values())
    sira = {"val": 0, "test": 1, "train": 2}
    adaylar = sorted(
        GRUPLAR,
        key=lambda ad: (0 if taban[ad] == 0 else 1, -(ham[ad] - taban[ad]), sira[ad]),
    )
    for ad in adaylar[:kalan]:
        taban[ad] += 1
    uyarilar = []
    if oturum_sayisi < 10 or any(taban[ad] == 0 for ad in GRUPLAR):
        uyarilar.append("oturum sayısı 70/10/20 ayrımını doldurmuyor")
    return taban, uyarilar


def ayir(oturum_kimlikleri):
    """Kimlikler sıralanır. Her kimlik tek gruba yazılır. Aynı girdi aynı sonucu verir."""
    kimlikler = sorted(str(kimlik) for kimlik in oturum_kimlikleri)
    if len(kimlikler) != len(set(kimlikler)):
        raise ValueError("oturum kimliği tekrarlı")
    sayilar, uyarilar = hedefler(len(kimlikler))
    kalan = dict(sayilar)
    gruplar = {ad: [] for ad in GRUPLAR}
    for kimlik in kimlikler:
        adaylar = [ad for ad in GRUPLAR if kalan[ad] > 0]
        secim = max(
            adaylar,
            key=lambda ad: (kalan[ad] / sayilar[ad], -GRUPLAR.index(ad)),
        )
        gruplar[secim].append(kimlik)
        kalan[secim] -= 1
    return {"gruplar": gruplar, "sayilar": sayilar, "uyarilar": uyarilar}


def sizinti(gruplar):
    gorulen = {}
    tekrar = []
    for ad, kimlikler in gruplar.items():
        for kimlik in kimlikler:
            if kimlik in gorulen:
                tekrar.append(kimlik)
            gorulen[kimlik] = ad
    return tekrar
