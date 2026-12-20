"""Plan bulunması ile fiziksel geçerlilik ayrıdır. Micro F1 hesabına girmez."""

from .init import DegerlendirmeHatasi
from .metrics import sizinti_denetle


def duzeltme_metrikleri(planlar, referanslar, recete=None):
    """Her karar noktası bir kovada kalır. Sonuç yoksa kayıt düşülmez."""
    plan_harita = _harita(planlar, "plan_yok")
    referans_harita = _harita(referanslar, "referans_plan_yok")
    if set(plan_harita) != set(referans_harita):
        if set(plan_harita) - set(referans_harita):
            raise DegerlendirmeHatasi("referans_plan_yok")
        raise DegerlendirmeHatasi("karar_noktasi_eslesmedi")
    sayac = {
        "degerlendirilen": 0,
        "plan_bulundu": 0,
        "fiziksel_gecerli": 0,
        "gecis_uyumsuz": 0,
        "recete_dogrulanmadi": 0,
        "arama_siniri": 0,
        "no_valid_plan": 0,
        "gerekmedi": 0,
        "sonuc_yok": 0,
        "tasarruf_uyumsuz": 0,
    }
    islem = 0
    tasarruf = 0
    tasarruf_adet = 0
    kapi = _kapi_acik(recete)
    for anahtar, plan in plan_harita.items():
        sizinti_denetle(plan)
        sonuc = _sinif(plan, recete, kapi)
        sayac["degerlendirilen"] += 1
        sayac[sonuc] += 1
        if plan.get("status") == "PLAN_FOUND":
            sayac["plan_bulundu"] += 1
        if sonuc != "fiziksel_gecerli":
            continue
        sayi = plan.get("operation_count")
        islem += sayi
        fark = _tasarruf(plan, referans_harita[anahtar], recete)
        if fark is None:
            sayac["tasarruf_uyumsuz"] += 1
            continue
        tasarruf += fark
        tasarruf_adet += 1
    n = sayac["degerlendirilen"]
    parcalar = (
        sayac["arama_siniri"]
        + sayac["no_valid_plan"]
        + sayac["gerekmedi"]
        + sayac["recete_dogrulanmadi"]
        + sayac["gecis_uyumsuz"]
        + sayac["fiziksel_gecerli"]
        + sayac["sonuc_yok"]
    )
    if parcalar != n:
        raise DegerlendirmeHatasi("sayim_uyusmadi")
    sayac["plan_bulunma_orani"] = None if n == 0 else sayac["plan_bulundu"] / n
    sayac["gecerli_plan_orani"] = None if n == 0 else sayac["fiziksel_gecerli"] / n
    uretilen = sayac["plan_bulundu"]
    sayac["plan_gecerlilik_orani"] = None if uretilen == 0 else sayac["fiziksel_gecerli"] / uretilen
    sayac["cozum_bulunamadi"] = sayac["no_valid_plan"]
    sayac["islem_sayisi"] = islem
    sayac["islem_tasarrufu"] = None if tasarruf_adet == 0 else tasarruf
    sayac["f1_disi"] = True
    return sayac


def _sinif(plan, recete, kapi):
    durum = plan.get("arama_durumu")
    status = plan.get("status")
    if durum == "ARAMA_SINIRI":
        if status is not None:
            raise DegerlendirmeHatasi("arama_siniri_cozum_degil")
        return "arama_siniri"
    if status == "NO_VALID_PLAN":
        if plan.get("operation_count") not in (0, None):
            raise DegerlendirmeHatasi("plan_gecersiz")
        return "no_valid_plan"
    if status == "NOT_REQUIRED":
        return "gerekmedi"
    if status != "PLAN_FOUND":
        return "sonuc_yok"
    if recete is None or not kapi:
        return "recete_dogrulanmadi"
    dogrulama = _gecis_dogrula(recete, plan.get("start_state"), plan.get("ordered_actions"), plan.get("target_state"))
    if dogrulama is None or plan.get("operation_count") != len(plan.get("ordered_actions") or []):
        return "sonuc_yok"
    if dogrulama is not True:
        return "gecis_uyumsuz"
    return "fiziksel_gecerli"


def _tasarruf(plan, referans, recete):
    if referans.get("reference_plan_valid") is not True:
        return None
    if plan.get("start_state") != referans.get("start_state"):
        return None
    if plan.get("target_state") != referans.get("target_state"):
        return None
    adimlar = referans.get("reference_actions")
    hedef = referans.get("reference_operation_count")
    if type(hedef) is not int or not isinstance(adimlar, list) or hedef != len(adimlar) or hedef < 1:
        return None
    if _gecis_dogrula(recete, referans.get("start_state"), adimlar, referans.get("target_state")) is not True:
        return None
    return hedef - plan["operation_count"]


def _gecis_dogrula(recete, baslangic, adimlar, hedef):
    if not isinstance(baslangic, dict) or not baslangic:
        return None
    if not isinstance(hedef, dict) or set(hedef) != set(baslangic):
        return None
    if not isinstance(adimlar, list) or not adimlar:
        return None
    from recovery.state import AssemblyState
    from recovery.state_graph import gecerli_kenarlar, uygula

    try:
        durum = AssemblyState.olustur(baslangic)
    except (TypeError, ValueError):
        return None
    for adim in adimlar:
        if not isinstance(adim, dict):
            return False
        action = adim.get("action")
        part_id = adim.get("part_id") or ""
        region_id = adim.get("region_id") or ""
        eslesen = [
            kenar
            for kenar in gecerli_kenarlar(recete, durum)
            if kenar.action == action and kenar.part_id == part_id and kenar.region_id == region_id
        ]
        if len(eslesen) != 1:
            return False
        try:
            durum = uygula(durum, eslesen[0])
        except KeyError:
            return False
    for part_id, istenen in hedef.items():
        if durum.durum(part_id) != istenen:
            return False
    return True


def _kapi_acik(recete):
    if not isinstance(recete, dict):
        return False
    from recovery.mcra import uretim_kapisi_acik

    return uretim_kapisi_acik(recete)


def _harita(kayitlar, kod):
    if not isinstance(kayitlar, list):
        raise DegerlendirmeHatasi(kod)
    harita = {}
    for kayit in kayitlar:
        if not isinstance(kayit, dict):
            raise DegerlendirmeHatasi(kod)
        oturum = kayit.get("session_id")
        nokta = kayit.get("decision_point_id")
        if not isinstance(oturum, str) or not oturum or not isinstance(nokta, str) or not nokta:
            raise DegerlendirmeHatasi(kod)
        anahtar = (oturum, nokta)
        if anahtar in harita:
            raise DegerlendirmeHatasi("karar_noktasi_tekrarli")
        harita[anahtar] = kayit
    return harita
