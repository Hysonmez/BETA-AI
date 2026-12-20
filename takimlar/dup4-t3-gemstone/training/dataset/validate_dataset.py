"""YOLO etiket denetimi. Montaj durumu sınıf değildir. Görüntü üretmez."""

from pathlib import Path


SINIFLAR = {
    0: "shaft",
    1: "bearing",
    2: "washer",
    3: "circlip",
    4: "cover",
}

YASAK_ADLAR = ("FULL", "PARTIAL", "MISSING", "UNKNOWN")


def etiket_hatalari(metin):
    """Her satır: sınıf, merkez x, merkez y, genişlik, yükseklik. Değerler 0 ile 1 arasındadır."""
    hatalar = []
    for sira, satir in enumerate(metin.splitlines(), start=1):
        parca = satir.strip()
        if not parca or parca.startswith("#"):
            continue
        if any(ad in parca.upper().split() for ad in YASAK_ADLAR):
            hatalar.append("satır {0}: montaj durumu sınıf olamaz".format(sira))
            continue
        alanlar = parca.split()
        if len(alanlar) != 5:
            hatalar.append("satır {0}: beş alan gerekir".format(sira))
            continue
        try:
            sinif = int(alanlar[0])
        except ValueError:
            hatalar.append("satır {0}: sınıf kimliği sayı değil".format(sira))
            continue
        if sinif not in SINIFLAR:
            hatalar.append("satır {0}: sınıf kimliği 0-4 dışında".format(sira))
            continue
        try:
            x, y, genislik, yukseklik = (float(alan) for alan in alanlar[1:])
        except ValueError:
            hatalar.append("satır {0}: koordinat sayı değil".format(sira))
            continue
        if not _birim(x) or not _birim(y):
            hatalar.append("satır {0}: merkez 0 ile 1 arasında değil".format(sira))
        if not _boyut(genislik) or not _boyut(yukseklik):
            hatalar.append("satır {0}: genişlik veya yükseklik geçersiz".format(sira))
            continue
        if x - genislik / 2 < -1e-6 or x + genislik / 2 > 1 + 1e-6:
            hatalar.append("satır {0}: kutu yatayda çerçeve dışında".format(sira))
        if y - yukseklik / 2 < -1e-6 or y + yukseklik / 2 > 1 + 1e-6:
            hatalar.append("satır {0}: kutu dikeyde çerçeve dışında".format(sira))
    return hatalar


def etiket_dosyasi_dogrula(yol):
    dosya = Path(yol)
    if not dosya.is_file():
        return ["etiket dosyası yok"]
    return etiket_hatalari(dosya.read_text(encoding="utf-8"))


def yaml_siniflari(metin):
    """Küçük data.yaml okuyucusu. PyYAML gerekmez."""
    siniflar = {}
    for satir in metin.splitlines():
        parca = satir.split("#", 1)[0].strip()
        if ":" not in parca:
            continue
        anahtar, deger = parca.split(":", 1)
        anahtar = anahtar.strip()
        deger = deger.strip()
        if anahtar.isdigit() and deger:
            siniflar[int(anahtar)] = deger
    return siniflar


def yaml_hatalari(metin):
    bulunan = yaml_siniflari(metin)
    hatalar = []
    if bulunan != SINIFLAR:
        hatalar.append("sınıf kimlikleri kilitli beş sınıfla aynı değil")
    for ad in YASAK_ADLAR:
        if ad in metin.upper():
            hatalar.append("montaj durumu sınıf olarak yazılmış")
            break
    return hatalar


def _birim(deger):
    return deger == deger and 0 <= deger <= 1


def _boyut(deger):
    return deger == deger and 0 < deger <= 1
