"""Oturum hafızası. Kayıtlar oturum nesnesinin dışına çıkmaz."""

import copy

from core.init import UygulamaHatasi


OLAYLAR = {"OBSERVE", "INSTALL", "REMOVE", "CHANGE", "CLOSE", "RECHECK"}
YAZILAN = {"OBSERVE", "INSTALL", "CHANGE", "RECHECK", "REMOVE"}
KANIT_SIFIR = {"RECHECK", "INSTALL", "REMOVE", "CHANGE"}


def hafiza_ac(session_id):
    if not isinstance(session_id, str) or not session_id.strip():
        raise UygulamaHatasi("oturum_yok")
    return {
        "session_id": session_id,
        "session_status": "ACTIVE",
        "processed": [],
        "history": [],
        "parts": {},
        "last_timestamp_ms": None,
    }


def isle(hafiza, gozlem):
    """Aynı karar noktası aynı içerikle yeniden gelirse hafıza değişmez."""
    if not isinstance(hafiza, dict) or hafiza.get("session_status") not in ("ACTIVE", "CLOSED"):
        raise UygulamaHatasi("hafiza_yok")
    if gozlem.get("session_id") != hafiza.get("session_id"):
        raise UygulamaHatasi("oturum_farkli")
    if hafiza["session_status"] != "ACTIVE":
        raise UygulamaHatasi("oturum_kapali")
    zaman = gozlem.get("timestamp_ms")
    if type(zaman) is not int or zaman < 0:
        raise UygulamaHatasi("zaman_gecersiz")
    onceki = hafiza["last_timestamp_ms"]
    olay = gozlem.get("event_type")
    if olay not in OLAYLAR:
        raise UygulamaHatasi("olay_yok")
    nokta = gozlem.get("decision_point_id")
    if not isinstance(nokta, str) or not nokta:
        raise UygulamaHatasi("karar_noktasi_yok")
    if nokta in hafiza["processed"]:
        for kayit in hafiza["history"]:
            if kayit["decision_point_id"] == nokta:
                if kayit["observation"] == gozlem:
                    return hafiza
                raise UygulamaHatasi("karar_noktasi_tekrar")
        raise UygulamaHatasi("karar_noktasi_tekrar")
    if onceki is not None and zaman <= onceki:
        raise UygulamaHatasi("zaman_gecersiz")
    aday = copy.deepcopy(hafiza)
    if olay in YAZILAN:
        for parca in gozlem.get("parts") or []:
            aday["parts"][parca["part_id"]] = copy.deepcopy(parca)
        if olay == "REMOVE":
            for parca in gozlem.get("parts") or []:
                if parca.get("visibility") == "VISIBLE" and not _kutu_var(parca.get("bbox")):
                    aday["parts"][parca["part_id"]] = copy.deepcopy(parca)
    elif olay == "CLOSE":
        aday["session_status"] = "CLOSED"
        for parca in gozlem.get("parts") or []:
            aday["parts"][parca["part_id"]] = copy.deepcopy(parca)
    aday["history"].append(
        {
            "decision_point_id": nokta,
            "timestamp_ms": zaman,
            "event_type": olay,
            "observation": copy.deepcopy(gozlem),
        }
    )
    aday["processed"].append(nokta)
    aday["last_timestamp_ms"] = zaman
    hafiza.clear()
    hafiza.update(aday)
    return hafiza


def kanit_penceresi(hafiza):
    """RECHECK, INSTALL, REMOVE ve CHANGE sonrası eski kare yeni kanıt sayılmaz."""
    if not isinstance(hafiza, dict):
        return []
    gecmis = list(hafiza.get("history") or [])
    bas = 0
    onceki = None
    for indeks, kayit in enumerate(gecmis):
        olay = kayit.get("event_type")
        if olay in KANIT_SIFIR and onceki not in KANIT_SIFIR:
            bas = indeks
        onceki = olay
    return gecmis[bas:]


def _kutu_var(kutu):
    return isinstance(kutu, (list, tuple)) and len(kutu) == 4
