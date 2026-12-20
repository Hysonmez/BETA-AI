"""Kanıt yetersizse yeniden gözlem ister. Hata kodu ve plan yazmaz.

Deneysel OpenCV segman yöntemi bu modüle girmez.
Mesaj, görülen soruna özel yönlendirmedir.
"""

MESAJ = {
    "yakin": "Kamerayı montaj yuvasına yaklaştırınız.",
    "parlama": "Işık yansımasını azaltınız.",
    "segman": "Segman kanalını görünür hale getiriniz.",
    "kapak": "Kapak erişimini kontrol ediniz.",
    "bolge": "Montaj bölgesini yeniden gösteriniz.",
}
IZLENEN = ("washer_1", "circlip_1", "cover_1")
DOYGUN_ORAN = 0.35
UZAK_ORAN = 0.10


def talep(gozlem, karar=None, goruntu=None):
    """Ayrı gözlem talebi. E01 veya doğrulanmış MCRA planı değildir."""
    if not isinstance(gozlem, dict):
        return None
    if _karar_yeterli(karar):
        return None
    parcalar = {
        parca.get("part_id"): parca
        for parca in gozlem.get("parts") or []
        if isinstance(parca, dict)
    }
    mil = _kutu_var(parcalar.get("shaft_1"))
    rulman = _kutu_var(parcalar.get("bearing_1"))
    if not mil and not rulman:
        return _istek("bolge")
    if not mil or not rulman or _uzak(parcalar, goruntu):
        return _istek("yakin")
    if _kapak_engel(parcalar):
        return _istek("kapak")
    if _parlama(goruntu) and _belirsiz(parcalar):
        return _istek("parlama")
    if _segman_belirsiz(parcalar):
        return _istek("segman")
    if _belirsiz(parcalar) or _yuva_belirsiz(parcalar):
        return _istek("bolge")
    return None


class TalepIz:
    """Aynı mesajı art arda yeni uyarı gibi göstermez."""

    def __init__(self):
        self.oturum = None
        self.son = None

    def uygula(self, istek, oturum=None):
        if oturum != self.oturum:
            self.oturum = oturum
            self.son = None
        if not isinstance(istek, dict):
            self.son = None
            return None
        mesaj = istek.get("mesaj")
        tekrar = mesaj == self.son
        self.son = mesaj
        kayit = dict(istek)
        kayit["tekrar"] = tekrar
        kayit["goster"] = True
        return kayit


def _istek(kod):
    return {
        "tur": "gozlem_talebi",
        "kod": kod,
        "mesaj": MESAJ[kod],
        "hata_kodu": None,
        "plan": None,
    }


def _karar_yeterli(karar):
    if not isinstance(karar, dict):
        return False
    if any(bulgu.get("error_code") == "E01" for bulgu in karar.get("findings") or []):
        return True
    durumlar = {
        parca.get("part_id"): parca.get("assembly_state")
        for parca in karar.get("parts") or []
        if isinstance(parca, dict)
    }
    return all(durumlar.get(ad) == "FULL" for ad in ("washer_1", "circlip_1"))


def _belirsiz(parcalar):
    for ad in IZLENEN:
        parca = parcalar.get(ad) or {}
        if parca.get("visibility") in ("UNKNOWN", "OCCLUDED"):
            return True
        if not _kutu_var(parca) and parca.get("visibility") != "VISIBLE":
            return True
    return False


def _yuva_belirsiz(parcalar):
    for ad in ("washer_1", "circlip_1"):
        parca = parcalar.get(ad) or {}
        if parca.get("visibility") != "VISIBLE" or (
            not _kutu_var(parca) and parca.get("yuva") != "bos"
        ):
            return True
    return False


def _segman_belirsiz(parcalar):
    parca = parcalar.get("circlip_1") or {}
    if parca.get("visibility") == "OCCLUDED":
        return False
    if parca.get("visibility") != "VISIBLE":
        return True
    return not _kutu_var(parca) and parca.get("yuva") != "bos"


def _kapak_engel(parcalar):
    kapak = parcalar.get("cover_1") or {}
    if kapak.get("visibility") == "OCCLUDED":
        return True
    if any((parcalar.get(ad) or {}).get("visibility") == "OCCLUDED" for ad in ("washer_1", "circlip_1")):
        return True
    return False


def _uzak(parcalar, goruntu):
    if goruntu is None:
        return False
    try:
        yukseklik, genislik = goruntu.shape[:2]
    except (AttributeError, ValueError):
        return False
    if genislik <= 0:
        return False
    for ad in ("shaft_1", "bearing_1"):
        kutu = (parcalar.get(ad) or {}).get("bbox")
        if not isinstance(kutu, (list, tuple)) or len(kutu) != 4:
            continue
        # Observation kutusu sol, üst, genişlik, yüksekliktir.
        if float(kutu[2]) < UZAK_ORAN * float(genislik):
            return True
    return False


def _kutu_var(parca):
    if not isinstance(parca, dict):
        return False
    kutu = parca.get("bbox")
    return isinstance(kutu, (list, tuple)) and len(kutu) == 4


def _parlama(goruntu):
    if goruntu is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    dizi = np.asarray(goruntu)
    if dizi.size == 0:
        return False
    if dizi.ndim == 3:
        parlak = dizi.max(axis=2) >= 250
    else:
        parlak = dizi >= 250
    return float(parlak.mean()) >= DOYGUN_ORAN
