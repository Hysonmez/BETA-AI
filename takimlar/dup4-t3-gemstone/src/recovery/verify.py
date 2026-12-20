"""Düzeltme sonrası doğrulama.

PLAN_FOUND uygulanmış düzeltme değildir. Micro F1 hesabına girmez.
Şema sonuçları SUCCESS, FAILED ve UNVERIFIED olarak kalır.
Kanıt yetersizliği FAILED değildir. Ayrım bu katmandadır.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from recovery.mcra import uretim_kapisi_acik


KOK = Path(__file__).resolve().parents[2]
_KARSILASTIR = {
    "lte": lambda gap, limit: gap <= limit,
    "gte": lambda gap, limit: gap >= limit,
    "eq": lambda gap, limit: gap == limit,
}


@dataclass(frozen=True)
class VerifySonucu:
    mesaj: dict | None
    neden: str
    kanit_yetersiz: bool
    hata_suruyor: bool
    yeni_hata: bool
    gercek_basari: bool
    temsil: bool
    metrik_degil: bool = True


def dogrula_plani(recete, plan, gozlemler, karar, *, ortam="production"):
    """Yeni gözlem ve yeni karar, düzeltmeden önceki zaman damgasından sonra olmalıdır."""
    temsil = isinstance(recete, dict) and recete.get("role") == "representative"
    if not isinstance(recete, dict):
        return _sonuc(None, "recete_gecersiz", True, False, False, False, False)
    if plan is None or not isinstance(plan, dict):
        return _sonuc(None, "plan_yok", True, False, False, False, temsil)
    if not _sema_uygun("recovery.schema.json", plan) or not _plan_tutarli(plan):
        return _sonuc(None, "plan_gecersiz", True, False, False, False, temsil)
    if (ortam != "test" or not temsil) and not uretim_kapisi_acik(recete):
        return _paket(
            plan,
            [],
            karar,
            "UNVERIFIED",
            [],
            "uretim_kapisi",
            True,
            False,
            False,
            False,
            temsil,
        )
    if not _sema_uygun("decision.schema.json", karar) or not _karar_tutarli(karar):
        return _paket(
            plan, [], karar, "UNVERIFIED", [], "karar_gecersiz", True, False, False, False, temsil
        )
    if karar.get("session_id") != plan.get("session_id"):
        return _paket(plan, [], karar, "UNVERIFIED", [], "oturum", True, False, False, False, temsil)
    if karar.get("decision_point_id") == plan.get("decision_point_id"):
        return _paket(
            plan, [], karar, "UNVERIFIED", [], "eski_karar_noktasi", True, False, False, False, temsil
        )
    yeniler, zaman_neden = _zaman_kaniti(plan, karar, gozlemler or [])
    if zaman_neden:
        return _paket(
            plan, yeniler, karar, "UNVERIFIED", [], zaman_neden, True, False, False, False, temsil
        )
    if plan.get("status") != "PLAN_FOUND":
        return _paket(
            plan, yeniler, karar, "UNVERIFIED", [], "plan_uygulanmadi", True, False, False, False, temsil
        )
    eksik, ihlal = _kanit_eksikleri(recete, plan, karar, yeniler)
    if eksik:
        return _paket(
            plan, yeniler, karar, "UNVERIFIED", [], eksik[0], True, False, False, False, temsil
        )
    if ihlal:
        kodlar = list(karar.get("error_codes") or [])
        if "E02" not in kodlar:
            kodlar.append("E02")
        adres = set(plan.get("addressed_error_codes") or [])
        return _paket(
            plan,
            yeniler,
            karar,
            "FAILED",
            kodlar,
            "tolerans_ihlali",
            False,
            True,
            any(kod not in adres for kod in kodlar),
            False,
            temsil,
        )
    kodlar = list(karar.get("error_codes") or [])
    if kodlar:
        adres = set(plan.get("addressed_error_codes") or [])
        return _paket(
            plan,
            yeniler,
            karar,
            "FAILED",
            kodlar,
            "hata_suruyor",
            False,
            True,
            any(kod not in adres for kod in kodlar),
            False,
            temsil,
        )
    gercek = ortam == "production" and uretim_kapisi_acik(recete) and _kamera(yeniler)
    return _paket(
        plan, yeniler, karar, "SUCCESS", [], "basari", False, False, False, gercek, temsil
    )


def _kanit_eksikleri(recete, plan, karar, gozlemler):
    eksik = []
    parcalar = {parca["part_id"]: parca for parca in karar.get("parts") or []}
    kodlar = set(karar.get("error_codes") or [])
    adres = set(plan.get("addressed_error_codes") or [])
    for part_id, _istenen in (plan.get("target_state") or {}).items():
        parca = parcalar.get(part_id)
        if parca is None or parca.get("assembly_state") == "UNKNOWN":
            eksik.append("unknown")
        elif parca.get("visibility") != "VISIBLE":
            eksik.append("ortulu")
    ihlal = False
    if "E02" in adres or "E02" in kodlar:
        e02 = _e02_durum(recete, gozlemler)
        if e02 == "tolerans_ihlali":
            ihlal = True
        elif e02:
            eksik.append(e02)
    if "E03" in adres or "E03" in kodlar:
        sira = _e03_neden(recete, plan, karar, gozlemler)
        if sira:
            eksik.append(sira)
    kapatma = _kapatma_eksik(recete, karar, gozlemler, kodlar, adres)
    if kapatma:
        eksik.append(kapatma)
    if not kodlar:
        for part_id, istenen in (plan.get("target_state") or {}).items():
            parca = parcalar.get(part_id)
            if parca is None:
                continue
            if parca.get("assembly_state") == "UNKNOWN" or parca.get("visibility") != "VISIBLE":
                continue
            if parca.get("assembly_state") != istenen:
                eksik.append("hedef_uyusmadi")
    return eksik, ihlal


def _e02_durum(recete, gozlemler):
    """Doğrulanmış tolerans ve karşılaştırıcı yoksa sayısal ölçüm başarı değildir."""
    gereksinimler = [
        olcu
        for olcu in recete.get("geometry_requirements") or []
        if olcu.get("measure") == "gap_mm" or olcu.get("error_code") == "E02"
    ]
    if not gereksinimler:
        return "tolerans_dogrulanmadi"
    for olcu in gereksinimler:
        gap = _son_gap(gozlemler, olcu.get("part_id"))
        if gap is None:
            return "olcu_yok"
        if not _tolerans_dogrulandi(recete, olcu):
            return "tolerans_dogrulanmadi"
        karsilastir = _KARSILASTIR.get(olcu.get("comparator"))
        if karsilastir is None or not karsilastir(gap, olcu.get("tolerance_mm")):
            return "tolerans_ihlali"
    return None


def _tolerans_dogrulandi(recete, olcu):
    dogrulama = recete.get("verification") or {}
    if dogrulama.get("status") != "VERIFIED" or dogrulama.get("tolerances_measured") is not True:
        return False
    if olcu.get("status") != "MEASURED" or olcu.get("comparator") not in _KARSILASTIR:
        return False
    return _sayi(olcu.get("tolerance_mm"))


def _son_gap(gozlemler, part_id):
    son = None
    for gozlem in sorted(gozlemler, key=lambda kayit: kayit.get("timestamp_ms") or 0):
        for parca in gozlem.get("parts") or []:
            if parca.get("part_id") != part_id:
                continue
            son = parca
    if son is None or son.get("visibility") != "VISIBLE" or not _sayi(son.get("gap_mm")):
        return None
    return son.get("gap_mm")


def _sayi(deger):
    return type(deger) in (int, float)


def _e03_neden(recete, plan, karar, gozlemler):
    beklenen = [
        (adim.get("action"), adim.get("part_id"))
        for adim in plan.get("ordered_actions") or []
        if adim.get("action") in ("REMOVE", "INSTALL") and adim.get("part_id")
    ]
    if not any(eylem == "REMOVE" for eylem, _parca in beklenen):
        return "sira_kaniti_yok"
    if not any(eylem == "INSTALL" for eylem, _parca in beklenen):
        return "sira_kaniti_yok"
    sirali = sorted(gozlemler, key=lambda kayit: kayit.get("timestamp_ms") or 0)
    indeks = 0
    zaman = -1
    kurulum = {}
    for eylem, part_id in beklenen:
        bulunan = None
        while indeks < len(sirali):
            gozlem = sirali[indeks]
            indeks += 1
            damga = gozlem.get("timestamp_ms")
            if type(damga) is not int or damga <= zaman:
                continue
            if gozlem.get("event_type") != eylem or not _gorunur(gozlem, part_id):
                continue
            bulunan = damga
            zaman = damga
            break
        if bulunan is None:
            return "sira_kaniti_yok"
        if eylem == "INSTALL":
            kurulum[part_id] = bulunan
    baglar = {}
    for kenar in recete.get("dependencies") or []:
        for once in kenar.get("depends_on") or []:
            baglar.setdefault(kenar.get("part_id"), [])
            if once not in baglar[kenar.get("part_id")]:
                baglar[kenar.get("part_id")].append(once)
    parcalar = {parca["part_id"]: parca for parca in karar.get("parts") or []}
    dokunulan = {part_id for _eylem, part_id in beklenen}
    for part_id, takilma in kurulum.items():
        for once in baglar.get(part_id, []):
            onceki = kurulum.get(once)
            if onceki is not None:
                if onceki >= takilma:
                    return "bagimlilik_sirasi"
                continue
            if once in dokunulan:
                return "bagimlilik_sirasi"
            parca = parcalar.get(once)
            if parca is None or parca.get("visibility") != "VISIBLE" or parca.get("assembly_state") != "FULL":
                return "bagimlilik_sirasi"
            for gozlem in sirali:
                damga = gozlem.get("timestamp_ms")
                if type(damga) is not int or damga >= takilma:
                    continue
                if gozlem.get("event_type") == "REMOVE" and not _kutulu(gozlem, once):
                    return "bagimlilik_sirasi"
    return None


def _kutulu(gozlem, part_id):
    for parca in gozlem.get("parts") or []:
        kutu = parca.get("bbox")
        if (
            parca.get("part_id") == part_id
            and parca.get("visibility") == "VISIBLE"
            and isinstance(kutu, list)
            and len(kutu) == 4
        ):
            return True
    return False


def _gorunur(gozlem, part_id):
    for parca in gozlem.get("parts") or []:
        if parca.get("part_id") == part_id and parca.get("visibility") == "VISIBLE":
            return True
    return False


def _kapatma_eksik(recete, karar, gozlemler, kodlar, adres):
    if "E04" not in adres and "E04" not in kodlar:
        return None
    kosullar = recete.get("close_preconditions") or []
    if not kosullar or not _kapak_gorunur(gozlemler):
        return "kapatma_kaniti_yok"
    parcalar = {parca["part_id"]: parca for parca in karar.get("parts") or []}
    uyumsuz = False
    for kosul in kosullar:
        for istenen in kosul.get("required_states") or []:
            parca = parcalar.get(istenen.get("part_id"))
            if parca is None or parca.get("visibility") != "VISIBLE" or parca.get("assembly_state") == "UNKNOWN":
                return "kapatma_kaniti_yok"
            if parca.get("assembly_state") != istenen.get("assembly_state"):
                uyumsuz = True
    if uyumsuz and "E04" in kodlar:
        return None
    if uyumsuz:
        return "kapatma_kaniti_yok"
    return None


def _kapak_gorunur(gozlemler):
    for gozlem in gozlemler:
        if gozlem.get("event_type") != "CLOSE":
            continue
        for parca in gozlem.get("parts") or []:
            if parca.get("class_name") == "cover" and parca.get("visibility") == "VISIBLE":
                return True
    return False


def _zaman_kaniti(plan, karar, gozlemler):
    """Farklı karar noktası kimliği, düzeltme sonrası kanıt değildir."""
    eski_nokta = plan.get("decision_point_id")
    yeni_nokta = karar.get("decision_point_id")
    karar_zaman = karar.get("timestamp_ms")
    if type(karar_zaman) is not int:
        return [], "kronoloji_yok"
    gecerli = []
    for gozlem in gozlemler:
        if not _sema_uygun("observation.schema.json", gozlem):
            continue
        if gozlem.get("session_id") != plan.get("session_id"):
            continue
        if type(gozlem.get("timestamp_ms")) is not int:
            continue
        gecerli.append(gozlem)
    sinirlar = [
        gozlem["timestamp_ms"]
        for gozlem in gecerli
        if gozlem.get("decision_point_id") == eski_nokta
    ]
    if not sinirlar:
        return [], "kronoloji_yok"
    sinir = max(sinirlar)
    if karar_zaman <= sinir:
        return [], "zaman_sirasi"
    adaylar = [gozlem for gozlem in gecerli if gozlem.get("decision_point_id") != eski_nokta]
    gec = [
        gozlem
        for gozlem in adaylar
        if sinir < gozlem["timestamp_ms"] <= karar_zaman
    ]
    if not gec and adaylar:
        return [], "zaman_sirasi"
    if not gec:
        return [], "eski_gozlem"
    if any(gozlem["timestamp_ms"] == diger["timestamp_ms"] and gozlem is not diger for gozlem in gec for diger in gec):
        return [], "zaman_sirasi"
    if not any(gozlem.get("decision_point_id") == yeni_nokta for gozlem in gec):
        return [], "kronoloji_yok"
    gec.sort(key=lambda kayit: kayit["timestamp_ms"])
    return gec, None


def _paket(plan, gozlemler, karar, sonuc, kodlar, neden, yetersiz, suruyor, yeni, gercek, temsil):
    kimlikler = []
    for gozlem in gozlemler:
        kare = gozlem.get("frame_id")
        if kare and kare not in kimlikler:
            kimlikler.append(kare)
    mesaj = {
        "schema_version": "1.3.0",
        "session_id": plan.get("session_id"),
        "decision_point_id": plan.get("decision_point_id"),
        "plan_id": plan.get("plan_id"),
        "new_observation_ids": kimlikler,
        "result": sonuc,
        "unresolved_errors": kodlar,
        "timestamp_ms": karar.get("timestamp_ms") or 0,
    }
    if not _sema_uygun("verification.schema.json", mesaj):
        return _sonuc(None, "sema_uyusmadi", True, False, False, False, temsil)
    return _sonuc(mesaj, neden, yetersiz, suruyor, yeni, gercek and sonuc == "SUCCESS", temsil)


def _plan_tutarli(plan):
    adimlar = plan.get("ordered_actions") or []
    if plan.get("operation_count") != len(adimlar):
        return False
    return [adim.get("step") for adim in adimlar] == list(range(1, len(adimlar) + 1))


def _karar_tutarli(karar):
    kodlar = set(karar.get("error_codes") or [])
    bulunan = {bulgu.get("error_code") for bulgu in karar.get("findings") or []}
    return kodlar == bulunan


def _kamera(gozlemler):
    return bool(gozlemler) and all(gozlem.get("source") == "camera" for gozlem in gozlemler)


def _sema_uygun(ad, kayit):
    try:
        Draft202012Validator(_sema(ad)).validate(kayit)
    except ValidationError:
        return False
    return True


def _sema(ad):
    return json.loads((KOK / "schemas" / ad).read_text(encoding="utf-8"))


def _sonuc(mesaj, neden, yetersiz, suruyor, yeni, gercek, temsil):
    return VerifySonucu(
        mesaj=mesaj,
        neden=neden,
        kanit_yetersiz=yetersiz,
        hata_suruyor=suruyor,
        yeni_hata=yeni,
        gercek_basari=gercek,
        temsil=temsil,
    )
