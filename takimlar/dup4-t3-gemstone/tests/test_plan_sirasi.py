"""MCRA ara durumları. Sıra sabit yazılmaz; bağımlılık kenarı takmayı keser.

Temsilî reçete fiziksel doğrulama değildir.

    py -3 tests/test_plan_sirasi.py
"""

import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from app import KararBaglanti
from evaluation.sentetik import _gozlem, ek_senaryolar
from evaluation.test_recetesi import kontrollu_kapi
from recovery.mcra import planla_karardan
from recovery.recover import kurtar
from recovery.state import AssemblyState
from recovery.state_graph import gecerli_kenarlar, ihlaller, uygula
from recovery.verify import dogrula_plani


PARCALAR = ("shaft_1", "bearing_1", "washer_1", "circlip_1", "cover_1")


def recete():
    return json.loads((KOK / "tests" / "fixtures" / "assembly_recipe_test.json").read_text(encoding="utf-8"))


def karar(durumlar, bulgular, kodlar):
    return {
        "session_id": "session_plan",
        "decision_point_id": "T02",
        "parts": [
            {
                "part_id": part_id,
                "assembly_state": deger,
                "visibility": "UNKNOWN" if deger == "UNKNOWN" else "VISIBLE",
            }
            for part_id, deger in durumlar.items()
        ],
        "findings": bulgular,
        "error_codes": kodlar,
    }


def taban(**degerler):
    durum = {part_id: "MISSING" for part_id in PARCALAR}
    durum.update(degerler)
    return durum


def adimlar(sonuc):
    return [(kenar.action, kenar.part_id) for kenar in sonuc.adimlar]


def ihlal_buyumez(recete_kaydi, baslangic, kenarlar):
    once = ihlaller(recete_kaydi, baslangic)
    durum = baslangic
    for kenar in kenarlar:
        durum = uygula(durum, kenar)
        yeni = ihlaller(recete_kaydi, durum)
        if not yeni.issubset(once):
            return False
        once = yeni
    return not once


def test_yanlis_sira_ust_parca_once_sokulur():
    kayit = recete()
    durumlar = taban(shaft_1="FULL", washer_1="FULL", circlip_1="FULL", cover_1="FULL")
    sonuc = planla_karardan(
        kayit,
        karar(durumlar, [{"error_code": "E03", "part_id": "washer_1"}], ["E03"]),
        ortam="test",
    )
    assert sonuc.durum == "PLAN_FOUND"
    assert adimlar(sonuc) == [
        ("REMOVE", "cover_1"),
        ("REMOVE", "circlip_1"),
        ("REMOVE", "washer_1"),
        ("INSTALL", "bearing_1"),
        ("INSTALL", "washer_1"),
        ("INSTALL", "circlip_1"),
        ("CLOSE", "cover_1"),
    ]
    assert ihlal_buyumez(kayit, AssemblyState.olustur(durumlar), sonuc.adimlar)


def test_eksik_segman_kapak_belirsizse_plan_yok():
    durumlar = taban(shaft_1="FULL", bearing_1="FULL", washer_1="FULL", cover_1="UNKNOWN")
    sonuc = planla_karardan(
        recete(),
        karar(durumlar, [{"error_code": "E01", "part_id": "circlip_1"}], ["E01"]),
        ortam="test",
    )
    assert sonuc.durum == "NO_VALID_PLAN"
    assert sonuc.neden == "erisim_belirsiz"
    assert sonuc.adimlar == ()


def test_eksik_segman_kapak_yoksa_takilir():
    durumlar = taban(shaft_1="FULL", bearing_1="FULL", washer_1="FULL")
    sonuc = planla_karardan(
        recete(),
        karar(durumlar, [{"error_code": "E01", "part_id": "circlip_1"}], ["E01"]),
        ortam="test",
    )
    assert adimlar(sonuc) == [("INSTALL", "circlip_1")]
    assert ihlal_buyumez(recete(), AssemblyState.olustur(durumlar), sonuc.adimlar)


def test_sentetik_oturum_planlari():
    kayit = recete()
    beklenen = {
        "session_dogru": [],
        "session_eksik_pul": [("INSTALL", "washer_1")],
        "session_eksik_segman": [],
        "session_yanlis_sira": [
            ("REMOVE", "cover_1"),
            ("REMOVE", "circlip_1"),
            ("REMOVE", "washer_1"),
            ("INSTALL", "bearing_1"),
            ("INSTALL", "washer_1"),
            ("INSTALL", "circlip_1"),
            ("CLOSE", "cover_1"),
        ],
    }
    neden = {}
    for ad, sira in beklenen.items():
        klasor = KOK / "sentetik-montaj" / ad / "observations"
        bag = KararBaglanti(kayit)
        karar = None
        for yol in sorted(klasor.glob("*.json")):
            gozlem = json.loads(yol.read_text(encoding="utf-8"))
            if gozlem.get("event_type") == "RECHECK":
                continue
            karar = bag.karar(gozlem)
        plan = kurtar(kayit, karar, ortam="test", plan_id="plan-" + ad)
        adim = [] if plan.mesaj is None else [(adim["action"], adim["part_id"]) for adim in plan.mesaj["ordered_actions"]]
        assert adim == sira
        neden[ad] = plan.neden
    assert neden["session_eksik_segman"] == "erisim_belirsiz"
    assert neden["session_eksik_pul"] == "plan"
    kayit = recete()
    klasor = KOK / "sentetik-montaj" / "session_yanlis_sira" / "observations"
    bag = KararBaglanti(kayit)
    karar = None
    for yol in sorted(klasor.glob("*.json")):
        karar = bag.karar(json.loads(yol.read_text(encoding="utf-8")))
    plan = kurtar(kayit, karar, ortam="test", plan_id="plan-sira")
    baslangic = AssemblyState.karardan(karar, list(PARCALAR))
    durum = baslangic
    once = ihlaller(kayit, durum)
    for adim in plan.mesaj["ordered_actions"]:
        kenar = next(
            aday
            for aday in gecerli_kenarlar(kayit, durum)
            if aday.action == adim["action"] and aday.part_id == adim["part_id"]
        )
        durum = uygula(durum, kenar)
        yeni = ihlaller(kayit, durum)
        assert yeni.issubset(once)
        once = yeni
    assert not once
    assert durum.durum("bearing_1") == "FULL"
    assert durum.durum("cover_1") == "FULL"


def _oturum(senaryo, recete_kaydi):
    gozlemler = [_gozlem(senaryo["oturum"], nokta) for nokta in senaryo["noktalar"]]
    bag = KararBaglanti(recete_kaydi)
    kararlar = [bag.karar(gozlem) for gozlem in gozlemler]
    return gozlemler, kararlar


def test_kalan_senaryolar_ve_dogrulama():
    from evaluation.sentetik import senaryolar

    kayit = recete()
    yetersiz = next(item for item in senaryolar() if item["oturum"] == "session_yetersiz")
    _gozlemler, kararlar = _oturum(yetersiz, kayit)
    assert kararlar[-1]["error_codes"] == []
    assert all(parca["assembly_state"] == "UNKNOWN" for parca in kararlar[-1]["parts"])

    duzeltme = next(item for item in senaryolar() if item["oturum"] == "session_duzeltme")
    gozlemler, kararlar = _oturum(duzeltme, kayit)
    assert kararlar[1]["error_codes"] == ["E01"]
    plan = kurtar(kayit, kararlar[1], ortam="test", plan_id="plan-duzeltme")
    assert plan.mesaj["status"] == "PLAN_FOUND"
    sonuc = dogrula_plani(kayit, plan.mesaj, gozlemler, kararlar[-1], ortam="test")
    assert sonuc.mesaj["result"] == "SUCCESS"
    assert sonuc.gercek_basari is False

    ek = {item["oturum"]: item for item in ek_senaryolar()}
    erken = ek["session_erken_kapatma"]
    erken_recete = kontrollu_kapi(kapat=True)
    _gozlemler, kararlar = _oturum(erken, erken_recete)
    assert kararlar[-1]["error_codes"] == ["E03", "E04"]
    erken_plan = kurtar(erken_recete, kararlar[-1], ortam="test", plan_id="plan-erken")
    assert erken_plan.mesaj["status"] == "PLAN_FOUND"
    durum = AssemblyState.karardan(kararlar[-1], list(PARCALAR))
    for adim in erken_plan.mesaj["ordered_actions"]:
        kenar = next(
            aday
            for aday in gecerli_kenarlar(erken_recete, durum)
            if aday.action == adim["action"] and aday.part_id == adim["part_id"]
        )
        durum = uygula(durum, kenar)

    basarisiz = ek["session_duzeltme_basarisiz"]
    gozlemler, kararlar = _oturum(basarisiz, kayit)
    plan = kurtar(kayit, kararlar[1], ortam="test", plan_id="plan-basarisiz")
    sonuc = dogrula_plani(kayit, plan.mesaj, gozlemler, kararlar[-1], ortam="test")
    assert sonuc.mesaj["result"] == "FAILED"
    assert sonuc.gercek_basari is False


def main():
    test_yanlis_sira_ust_parca_once_sokulur()
    test_eksik_segman_kapak_belirsizse_plan_yok()
    test_eksik_segman_kapak_yoksa_takilir()
    test_sentetik_oturum_planlari()
    test_kalan_senaryolar_ve_dogrulama()
    print("plan sirasi testleri gecti")


if __name__ == "__main__":
    main()
