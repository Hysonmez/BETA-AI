"""A–D kayıtlarını aynı karar noktaları üzerinde karşılaştırır. Model çağırmaz."""

from .init import DENEYLER, DegerlendirmeHatasi
from .metrics import hesapla, sizinti_denetle


def deneyleri_karsilastir(beklenen_oturumlar, tahminler):
    if not isinstance(tahminler, dict) or not tahminler:
        raise DegerlendirmeHatasi("deney_gecersiz")
    if any(ad not in DENEYLER for ad in tahminler):
        raise DegerlendirmeHatasi("deney_gecersiz")
    kumeler = []
    for ad in ("A", "B", "C", "D"):
        if ad not in tahminler:
            continue
        sizinti_denetle(tahminler[ad])
        kumeler.append(_noktalar(tahminler[ad]))
    if not kumeler:
        raise DegerlendirmeHatasi("deney_gecersiz")
    if any(kume != kumeler[0] for kume in kumeler):
        raise DegerlendirmeHatasi("karar_noktasi_eslesmedi")
    return {
        ad: hesapla(beklenen_oturumlar, tahminler[ad], ad)
        for ad in ("A", "B", "C", "D")
        if ad in tahminler
    }


def _noktalar(oturumlar):
    if not isinstance(oturumlar, list):
        raise DegerlendirmeHatasi("oturum_yok")
    kume = set()
    for oturum in oturumlar:
        if not isinstance(oturum, dict):
            raise DegerlendirmeHatasi("oturum_yok")
        kimlik = oturum.get("session_id")
        for nokta in oturum.get("decision_points") or []:
            if not isinstance(nokta, dict):
                raise DegerlendirmeHatasi("karar_noktasi_yok")
            anahtar = (kimlik, nokta.get("decision_point_id"))
            if anahtar in kume:
                raise DegerlendirmeHatasi("karar_noktasi_tekrarli")
            kume.add(anahtar)
    return kume
