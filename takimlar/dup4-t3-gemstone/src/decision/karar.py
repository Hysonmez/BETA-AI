"""Tek Observation alır. Reçete ve hafıza çağıran tarafta durur.

decision_engine.py bu modülde yoktur. Eksik kanıttan hata üretilmez.
"""

from core.contracts import mesaj_dogrula
from core.init import UygulamaHatasi

from decision.dama import hafiza_ac, isle
from decision.siniflar import eslesmeleri_oku, sinif_denetle
from decision.tespit import karar_govdesi


def karar_uret(recete, gozlem, hafiza=None):
    if not isinstance(recete, dict):
        raise UygulamaHatasi("recete_yok")
    gozlem = mesaj_dogrula("observation", gozlem)
    eslesme = eslesmeleri_oku()
    for parca in gozlem["parts"]:
        sinif_denetle(parca, eslesme)
    if hafiza is None:
        hafiza = hafiza_ac(gozlem["session_id"])
    isle(hafiza, gozlem)
    karar = mesaj_dogrula("decision", karar_govdesi(recete, gozlem, hafiza))
    kodlar = set(karar["error_codes"])
    bulunan = {bulgu["error_code"] for bulgu in karar["findings"]}
    if kodlar != bulunan:
        raise UygulamaHatasi("bulgu_uyumsuz")
    if any(not bulgu.get("rule_id") for bulgu in karar["findings"]):
        raise UygulamaHatasi("kural_kimligi_yok")
    return hafiza, karar
