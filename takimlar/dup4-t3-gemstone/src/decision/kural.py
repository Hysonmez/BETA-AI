"""Hata kimliği. Micro F1 bu alanı okumaz."""

from core.init import UygulamaHatasi


AILE = {
    "E01": "presence",
    "E02": "gap",
    "E03": "sequence",
    "E04": "close",
}
SIRA = ("E01", "E02", "E03", "E04")


def kural_kimligi(kod, part_id):
    aile = AILE.get(kod)
    if aile is None or not isinstance(part_id, str) or not part_id:
        raise UygulamaHatasi("kural_kimligi_yok")
    return "{0}.{1}".format(aile, part_id)


def bulgu_ekle(bulgular, kod, part_id, aciklama, kanitlar):
    """Aynı kod ve parça ikinci kez yazılmaz. rule_id boş kalmaz."""
    if any(kayit["error_code"] == kod and kayit["part_id"] == part_id for kayit in bulgular):
        return
    kimlik = kural_kimligi(kod, part_id)
    if not kimlik or not aciklama:
        raise UygulamaHatasi("kural_kimligi_yok")
    kanit = []
    for oge in kanitlar:
        if isinstance(oge, str) and oge and oge not in kanit:
            kanit.append(oge)
    bulgular.append(
        {
            "error_code": kod,
            "part_id": part_id,
            "rule_id": kimlik,
            "explanation": aciklama,
            "evidence_ids": kanit,
        }
    )


def kodlari_sirala(bulgular):
    bulunan = {kayit["error_code"] for kayit in bulgular}
    return [kod for kod in SIRA if kod in bulunan]
