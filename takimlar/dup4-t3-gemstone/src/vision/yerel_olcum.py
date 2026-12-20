"""Yerel süre etiketi. O1 ölçümü değildir. Tespit üretmez."""


def yerel_ozet(govde):
    """Süre sözlüğüne yerel etiket ekler. Sayıları kart sonucu yapmaz."""
    if not isinstance(govde, dict):
        raise ValueError("ozet")
    sonuc = dict(govde)
    sonuc["o1_olcumu"] = False
    sonuc["olcum_yeri"] = "yerel"
    return sonuc
