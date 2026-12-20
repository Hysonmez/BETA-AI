"""Test ortamı montaj kanıtı. Şema, karar motoru ve üretim reçetesi değildir.

Sayısal güven ve nesne kutusu montaj durumu üretmez.
Milimetre toleransı burada yoktur.
"""


DOLULUK = ("OCCUPIED", "EMPTY", "UNKNOWN")
OLCUM = ("CALIBRATED", "UNCALIBRATED", "UNKNOWN")
MONTAJ = ("VERIFIED", "PARTIAL", "UNVERIFIED", "UNKNOWN")
GEOMETRI = ("FIT", "UNFIT", "UNKNOWN")
GUVEN = ("RELIABLE", "UNRELIABLE", "UNKNOWN")
DURUMLAR = ("FULL", "PARTIAL", "MISSING", "UNKNOWN")

_KIMLIK = ("session_id", "frame_id", "part_id", "region_id", "evidence_id")
_ICERIK = (
    "region_occupancy",
    "measurement_status",
    "assembly_verification",
    "geometric_fit",
    "detection_reliability",
)


class KanitHatasi(Exception):
    def __init__(self, kod):
        super().__init__(kod)
        self.kod = kod


def kanit_olustur(
    session_id,
    frame_id,
    part_id,
    region_id,
    evidence_id,
    region_occupancy,
    measurement_status="UNKNOWN",
    assembly_verification="UNKNOWN",
    geometric_fit="UNKNOWN",
    detection_reliability="UNKNOWN",
):
    kayit = {
        "session_id": session_id,
        "frame_id": frame_id,
        "part_id": part_id,
        "region_id": region_id,
        "evidence_id": evidence_id,
        "region_occupancy": region_occupancy,
        "measurement_status": measurement_status,
        "assembly_verification": assembly_verification,
        "geometric_fit": geometric_fit,
        "detection_reliability": detection_reliability,
    }
    kanit_dogrula(kayit)
    return kayit


def kanit_dogrula(kanit):
    if not isinstance(kanit, dict):
        raise KanitHatasi("kanit_gecersiz")
    for alan in _KIMLIK:
        if not isinstance(kanit.get(alan), str) or not kanit[alan].strip():
            raise KanitHatasi("{0}_yok".format(alan))
    if kanit.get("region_occupancy") not in DOLULUK:
        raise KanitHatasi("doluluk_gecersiz")
    if kanit.get("measurement_status") not in OLCUM:
        raise KanitHatasi("olcum_gecersiz")
    if kanit.get("assembly_verification", "UNKNOWN") not in MONTAJ:
        raise KanitHatasi("montaj_gecersiz")
    if kanit.get("geometric_fit", "UNKNOWN") not in GEOMETRI:
        raise KanitHatasi("geometri_gecersiz")
    if kanit.get("detection_reliability", "UNKNOWN") not in GUVEN:
        raise KanitHatasi("guven_gecersiz")
    return kanit


def kanitlari_kullan(kanitlar):
    """Tek oturum ve tek kare. Karışık kayıt birleşmez."""
    if not isinstance(kanitlar, list) or not kanitlar:
        raise KanitHatasi("kanit_yok")
    oturum = None
    kare = None
    for kanit in kanitlar:
        kanit_dogrula(kanit)
        if oturum is None:
            oturum = kanit["session_id"]
            kare = kanit["frame_id"]
            continue
        if kanit["session_id"] != oturum or kanit["frame_id"] != kare:
            raise KanitHatasi("kanit_karisti")
    return _tekillestir(kanitlar)


def durum_cikar(parca, kanitlar, session_id, frame_id, beklenen_bolge):
    """Kutu ve doluluk tek başına FULL değildir. Çelişki UNKNOWN kalır."""
    if not isinstance(parca, dict):
        return "UNKNOWN"
    if parca.get("visibility") != "VISIBLE":
        return "UNKNOWN"
    if not isinstance(parca.get("evidence_id"), str) or not parca["evidence_id"].strip():
        return "UNKNOWN"
    if not isinstance(beklenen_bolge, str) or not beklenen_bolge.strip():
        return "UNKNOWN"
    if parca.get("region_id") not in (None, beklenen_bolge):
        return "UNKNOWN"
    adaylar = []
    for kanit in kanitlar or []:
        kanit_dogrula(kanit)
        if kanit["session_id"] != session_id or kanit["frame_id"] != frame_id:
            continue
        if kanit["part_id"] != parca.get("part_id") or kanit["evidence_id"] != parca["evidence_id"]:
            continue
        if kanit["region_id"] != beklenen_bolge:
            return "UNKNOWN"
        adaylar.append(kanit)
    if not adaylar:
        return "UNKNOWN"
    try:
        secilen = _tekillestir(adaylar)
    except KanitHatasi:
        return "UNKNOWN"
    kanit = secilen[0]
    if len(secilen) != 1:
        return "UNKNOWN"
    if kanit["detection_reliability"] == "UNRELIABLE":
        return "UNKNOWN"
    if kanit["region_occupancy"] == "EMPTY" and kanit["assembly_verification"] in ("UNKNOWN", "UNVERIFIED"):
        if kanit["geometric_fit"] in ("UNKNOWN", "UNFIT"):
            return "MISSING"
        return "UNKNOWN"
    if (
        kanit["region_occupancy"] == "OCCUPIED"
        and kanit["assembly_verification"] == "PARTIAL"
        and kanit["geometric_fit"] != "FIT"
    ):
        return "PARTIAL"
    if (
        kanit["region_occupancy"] == "OCCUPIED"
        and kanit["assembly_verification"] == "VERIFIED"
        and kanit["geometric_fit"] == "FIT"
    ):
        return "FULL"
    return "UNKNOWN"


def _tekillestir(kanitlar):
    benzersiz = []
    for kanit in kanitlar:
        ayni = None
        for kayit in benzersiz:
            if all(kayit[alan] == kanit[alan] for alan in _KIMLIK):
                ayni = kayit
                break
        if ayni is None:
            benzersiz.append(kanit)
            continue
        if any(ayni.get(alan) != kanit.get(alan) for alan in _ICERIK):
            raise KanitHatasi("kanit_celiski")
    return benzersiz
