"""Verify sayıları. Hata tespiti F1 değerine eklenmez."""

from .init import DegerlendirmeHatasi


_SONUCLAR = ("SUCCESS", "FAILED", "UNVERIFIED")


def dogrulama_metrikleri(kayitlar, beklenen_anahtarlar=None):
    if not isinstance(kayitlar, list):
        raise DegerlendirmeHatasi("dogrulama_gecersiz")
    sayim = {ad: 0 for ad in _SONUCLAR}
    mesaj_yok = 0
    gorulen = set()
    for kayit in kayitlar:
        if not isinstance(kayit, dict):
            raise DegerlendirmeHatasi("dogrulama_gecersiz")
        oturum = kayit.get("session_id")
        nokta = kayit.get("decision_point_id")
        if not isinstance(oturum, str) or not oturum or not isinstance(nokta, str) or not nokta:
            raise DegerlendirmeHatasi("dogrulama_gecersiz")
        anahtar = (oturum, nokta)
        if anahtar in gorulen:
            raise DegerlendirmeHatasi("karar_noktasi_tekrarli")
        gorulen.add(anahtar)
        sonuc = kayit.get("result")
        if sonuc is None:
            mesaj_yok += 1
            continue
        if sonuc not in sayim:
            raise DegerlendirmeHatasi("dogrulama_gecersiz")
        sayim[sonuc] += 1
    if beklenen_anahtarlar is not None and set(beklenen_anahtarlar) != gorulen:
        if set(beklenen_anahtarlar) - gorulen:
            raise DegerlendirmeHatasi("karar_noktasi_eksik")
        raise DegerlendirmeHatasi("karar_noktasi_eslesmedi")
    toplam = sum(sayim.values()) + mesaj_yok
    return {
        "SUCCESS": sayim["SUCCESS"],
        "FAILED": sayim["FAILED"],
        "UNVERIFIED": sayim["UNVERIFIED"],
        "mesaj_yok": mesaj_yok,
        "basari_orani": None if toplam == 0 else sayim["SUCCESS"] / toplam,
        "f1_disi": True,
    }
