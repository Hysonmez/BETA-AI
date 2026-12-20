"""MCRA çekirdeği. Temsilî reçete yazılım testidir; skor ve fiziksel doğrulama değildir.

    py -3 tests/test_mcra.py
"""

import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "tests"))

from recovery.mcra import inceleme_listesi, planla, planla_karardan, recovery_govdesi, uretim_kapisi_acik
from recovery.state import AssemblyState
from test_assembly_recipe import uretimde_kullanilabilir
from test_contracts import plan_capraz


PARCALAR = ("shaft_1", "bearing_1", "washer_1", "circlip_1", "cover_1")


def yukle(yol):
    return json.loads(Path(yol).read_text(encoding="utf-8"))


def temsil():
    return yukle(KOK / "tests" / "fixtures" / "assembly_recipe_mock.json")


def gercek():
    return yukle(KOK / "configs" / "assembly_recipe.json")


def sema():
    return yukle(KOK / "schemas" / "recovery.schema.json")


def durum(**degerler):
    taban = {part_id: "MISSING" for part_id in PARCALAR}
    taban.update(degerler)
    return AssemblyState.olustur(taban)


def karar(durumlar, bulgular, kodlar):
    return {
        "session_id": "session_test",
        "decision_point_id": "T00",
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


def govde(sonuc):
    return recovery_govdesi(
        sonuc,
        session_id="session_test",
        decision_point_id="T00",
        plan_id="plan_test",
    )


def dogrula(kayit):
    Draft202012Validator(sema()).validate(kayit)
    assert plan_capraz(kayit) == []
    assert kayit["cost_model"] == "UNIFORM_BFS"
    assert kayit["operation_count"] == len(kayit["ordered_actions"])
    for adim, kayit_adimi in enumerate(kayit["ordered_actions"], start=1):
        assert kayit_adimi["step"] == adim
        assert "part_id" in kayit_adimi or "region_id" in kayit_adimi
    for deger in kayit["target_state"].values():
        assert deger in ("FULL", "MISSING")


def test_eksik_parca():
    taban = {part_id: "MISSING" for part_id in PARCALAR}
    taban.update({"shaft_1": "FULL", "bearing_1": "FULL"})
    sonuc = planla_karardan(
        temsil(),
        karar(taban, [{"error_code": "E01", "part_id": "washer_1"}], ["E01"]),
        ortam="test",
    )
    assert sonuc.temsil
    assert sonuc.durum == "PLAN_FOUND"
    assert [kenar.action for kenar in sonuc.adimlar] == ["INSTALL"]
    assert sonuc.adimlar[0].part_id == "washer_1"
    assert sonuc.hedef_sozlugu()["circlip_1"] == "MISSING"
    assert sonuc.hedef_sozlugu()["cover_1"] == "MISSING"
    assert len(sonuc.adimlar) == 1
    dogrula(govde(sonuc))


def test_kismi_montaj():
    taban = {part_id: "MISSING" for part_id in PARCALAR}
    taban.update({"shaft_1": "FULL", "bearing_1": "PARTIAL"})
    sonuc = planla_karardan(
        temsil(),
        karar(taban, [{"error_code": "E02", "part_id": "bearing_1"}], ["E02"]),
        ortam="test",
    )
    assert [ (kenar.action, kenar.part_id) for kenar in sonuc.adimlar ] == [("ADJUST", "bearing_1")]
    assert sonuc.hedef_sozlugu()["washer_1"] == "MISSING"
    assert sonuc.hedef_sozlugu()["bearing_1"] == "FULL"
    dogrula(govde(sonuc))


def test_ornek_karar_iki_adim():
    recete = temsil()
    karar_kaydi = yukle(KOK / "examples" / "decision.json")
    sonuc = planla_karardan(recete, karar_kaydi, ortam="test")
    assert sonuc.temsil
    assert [(kenar.action, kenar.part_id) for kenar in sonuc.adimlar] == [
        ("ADJUST", "bearing_1"),
        ("REMOVE", "circlip_1"),
        ("INSTALL", "washer_1"),
        ("INSTALL", "circlip_1"),
    ]
    hedef = sonuc.hedef_sozlugu()
    assert hedef["cover_1"] == "MISSING"
    assert hedef["circlip_1"] == "FULL"
    assert "CLOSE" not in [kenar.action for kenar in sonuc.adimlar]
    assert all(olcu["tolerance_mm"] is None for olcu in recete["geometry_requirements"])
    kayit = recovery_govdesi(
        sonuc,
        session_id=karar_kaydi["session_id"],
        decision_point_id=karar_kaydi["decision_point_id"],
        plan_id="plan_representative",
    )
    dogrula(kayit)
    assert kayit["addressed_error_codes"] == ["E01", "E02"]
    assert kayit["operation_count"] == 4


def test_erisim_engeli_plani_yok():
    taban = {part_id: "MISSING" for part_id in PARCALAR}
    taban.update({"shaft_1": "FULL", "bearing_1": "FULL", "washer_1": "FULL", "cover_1": "FULL"})
    sonuc = planla(
        temsil(),
        AssemblyState.olustur(taban),
        {"washer_1": "MISSING"},
        ortam="test",
    )
    assert sonuc.durum == "NO_VALID_PLAN"
    assert sonuc.neden == "ulasilamaz"
    assert sonuc.adimlar == ()


def test_bagimlilik_ihlali():
    """E03 kanıtı temsilî reçetedeki REMOVE ve INSTALL geçitleridir. Yeni kural eklenmez."""
    taban = {part_id: "MISSING" for part_id in PARCALAR}
    taban.update({"shaft_1": "FULL", "washer_1": "FULL"})
    sonuc = planla_karardan(
        temsil(),
        karar(taban, [{"error_code": "E03", "part_id": "washer_1"}], ["E03"]),
        ortam="test",
    )
    assert [(kenar.action, kenar.part_id) for kenar in sonuc.adimlar] == [
        ("REMOVE", "washer_1"),
        ("INSTALL", "bearing_1"),
        ("INSTALL", "washer_1"),
    ]
    assert sonuc.hedef_sozlugu()["washer_1"] == "FULL"
    assert sonuc.hedef_sozlugu()["cover_1"] == "MISSING"
    assert sonuc.hedef_sozlugu()["circlip_1"] == "MISSING"
    assert sonuc.adreslenen == ("E03",)
    dogrula(govde(sonuc))


def test_e03_gecis_yoksa_basari_yok():
    taban = {part_id: "MISSING" for part_id in PARCALAR}
    taban.update({"shaft_1": "FULL", "bearing_1": "FULL", "circlip_1": "FULL"})
    sonuc = planla_karardan(
        temsil(),
        karar(taban, [{"error_code": "E03", "part_id": "circlip_1"}], ["E03"]),
        ortam="test",
    )
    assert sonuc.durum == "PLAN_FOUND"
    assert [(kenar.action, kenar.part_id) for kenar in sonuc.adimlar] == [
        ("REMOVE", "circlip_1"),
        ("INSTALL", "washer_1"),
        ("INSTALL", "circlip_1"),
    ]
    kayit = govde(sonuc)
    dogrula(kayit)
    assert kayit["status"] == "PLAN_FOUND"
    taban["cover_1"] = "FULL"
    kapali = planla_karardan(
        temsil(),
        karar(taban, [{"error_code": "E03", "part_id": "circlip_1"}], ["E03"]),
        ortam="test",
    )
    assert kapali.durum == "NO_VALID_PLAN"
    assert kapali.neden == "e03_kanit_yok"
    assert kapali.adimlar == ()


def test_e04_ve_belirsizlik_not_required_degil():
    tam = {part_id: "FULL" for part_id in PARCALAR}
    e04 = planla_karardan(
        temsil(),
        karar(tam, [{"error_code": "E04", "part_id": "cover_1"}], ["E04"]),
        ortam="test",
    )
    assert e04.durum != "NOT_REQUIRED"
    assert e04.neden == "e04_kanit_yok"
    assert e04.adimlar == ()
    belirsiz = {part_id: "FULL" for part_id in PARCALAR}
    belirsiz["cover_1"] = "UNKNOWN"
    sonuc = planla_karardan(temsil(), karar(belirsiz, [], []), ortam="test")
    assert sonuc.durum == "NO_VALID_PLAN"
    assert sonuc.neden == "belirsiz"


def test_gecersiz_kapatma_ulasilamaz():
    sonuc = planla(temsil(), durum(), {"cover_1": "FULL"}, ortam="test")
    assert sonuc.durum == "NO_VALID_PLAN"
    assert sonuc.neden == "ulasilamaz"
    assert all(kenar.action != "CLOSE" for kenar in sonuc.adimlar)


def test_unknown_guvenli():
    taban = {part_id: "FULL" for part_id in PARCALAR}
    taban["bearing_1"] = "UNKNOWN"
    taban["cover_1"] = "MISSING"
    sonuc = planla_karardan(
        temsil(),
        karar(taban, [{"error_code": "E02", "part_id": "bearing_1"}], ["E02"]),
        ortam="test",
    )
    assert sonuc.durum == "NO_VALID_PLAN"
    assert sonuc.neden == "unknown_hedef"
    assert sonuc.hedef == ()
    assert "FULL" not in sonuc.hedef_sozlugu().values()


def test_unknown_diger_parcaya_yayilmaz():
    taban = {part_id: "MISSING" for part_id in PARCALAR}
    taban.update({"shaft_1": "FULL", "bearing_1": "FULL", "cover_1": "UNKNOWN"})
    sonuc = planla_karardan(
        temsil(),
        karar(taban, [{"error_code": "E01", "part_id": "washer_1"}], ["E01"]),
        ortam="test",
    )
    assert sonuc.durum == "PLAN_FOUND"
    assert "cover_1" not in sonuc.hedef_sozlugu()
    assert sonuc.adimlar[0].part_id == "washer_1"
    dogrula(govde(sonuc))


def test_zaten_dogru():
    taban = {part_id: "MISSING" for part_id in PARCALAR}
    taban.update({"shaft_1": "FULL", "bearing_1": "FULL", "washer_1": "FULL"})
    sonuc = planla_karardan(temsil(), karar(taban, [], []), ortam="test")
    assert sonuc.durum == "NOT_REQUIRED"
    assert sonuc.neden == "hedef_zaten"
    assert sonuc.adimlar == ()
    kayit = govde(sonuc)
    dogrula(kayit)
    assert kayit["status"] == "NOT_REQUIRED"
    assert kayit["target_state"] == {}
    dongu = planla(
        temsil(),
        durum(shaft_1="FULL", bearing_1="FULL", washer_1="FULL"),
        {"shaft_1": "FULL", "bearing_1": "FULL", "washer_1": "FULL"},
        ortam="test",
    )
    assert dongu.durum == "NOT_REQUIRED"
    assert dongu.genisletilen == 0


def test_coklu_yol_en_kisa_ve_deterministik():
    baslangic = durum(washer_1="FULL")
    hedefler = {"shaft_1": "FULL", "washer_1": "MISSING"}
    birinci = planla(temsil(), baslangic, hedefler, ortam="test")
    ikinci = planla(temsil(), baslangic, hedefler, ortam="test")
    eylemler = [(kenar.action, kenar.part_id) for kenar in birinci.adimlar]
    assert eylemler == [("INSTALL", "shaft_1"), ("REMOVE", "washer_1")]
    assert eylemler == [(kenar.action, kenar.part_id) for kenar in ikinci.adimlar]
    assert birinci.genisletilen == ikinci.genisletilen
    assert len(birinci.adimlar) == 2
    assert all(kenar.maliyet == 1 for kenar in birinci.adimlar)


def test_arama_siniri_ayri():
    baslangic = durum(washer_1="FULL")
    hedefler = {"shaft_1": "FULL", "washer_1": "MISSING"}
    sinir = planla(temsil(), baslangic, hedefler, ortam="test", dugum_siniri=1)
    assert sinir.durum == "ARAMA_SINIRI"
    assert sinir.neden == "arama_siniri"
    assert govde(sinir) is None
    bulunan = planla(temsil(), baslangic, hedefler, ortam="test", dugum_siniri=2)
    assert bulunan.durum == "PLAN_FOUND"
    imkansiz = planla(temsil(), durum(), {"cover_1": "FULL"}, ortam="test", dugum_siniri=30)
    assert imkansiz.durum == "NO_VALID_PLAN"
    assert imkansiz.neden == "ulasilamaz"


def test_uretim_recetesi_plan_kurmaz():
    ornek = yukle(KOK / "examples" / "decision.json")
    for recete in (gercek(), temsil()):
        assert uretim_kapisi_acik(recete) is uretimde_kullanilabilir(recete)
        assert uretim_kapisi_acik(recete) is False
        sonuc = planla_karardan(recete, ornek, ortam="production")
        assert sonuc.durum == "NO_VALID_PLAN"
        assert sonuc.neden == "uretim_kapisi"
        assert sonuc.adimlar == ()
        kayit = govde(sonuc)
        dogrula(kayit)
        assert kayit["status"] == "NO_VALID_PLAN"
    assert planla_karardan(gercek(), ornek, ortam="test").neden == "uretim_kapisi"


def test_unknown_inceleme_durumu_degistirmez():
    taban = {part_id: "UNKNOWN" for part_id in PARCALAR}
    taban["washer_1"] = "MISSING"
    taban["circlip_1"] = "FULL"
    kayit = karar(taban, [{"error_code": "E01", "part_id": "washer_1"}, {"error_code": "E03", "part_id": "circlip_1"}], ["E01", "E03"])
    liste = inceleme_listesi(temsil(), kayit)
    kimlikler = {oge["part_id"] for oge in liste}
    assert "shaft_1" in kimlikler
    assert "bearing_1" in kimlikler
    assert "cover_1" not in kimlikler
    assert all(oge["action"] == "INSPECT" for oge in liste)
    assert taban["shaft_1"] == "UNKNOWN"
    assert taban["washer_1"] == "MISSING"
    bilinen = {part_id: "MISSING" for part_id in PARCALAR}
    bilinen.update({"shaft_1": "FULL", "bearing_1": "FULL", "cover_1": "UNKNOWN"})
    assert inceleme_listesi(temsil(), karar(bilinen, [{"error_code": "E01", "part_id": "washer_1"}], ["E01"])) == ()


def test_gecersiz_hedef_reddedilir():
    sonuc = planla(temsil(), durum(bearing_1="PARTIAL"), {"bearing_1": "PARTIAL"}, ortam="test")
    assert sonuc.neden == "gecersiz_hedef"
    eksik = planla_karardan(
        temsil(),
        karar(
            {part_id: "MISSING" for part_id in PARCALAR},
            [{"error_code": "E01", "part_id": "yok_1"}],
            ["E01"],
        ),
        ortam="test",
    )
    assert eksik.neden == "tanimsiz_parca"


def main():
    test_eksik_parca()
    test_kismi_montaj()
    test_ornek_karar_iki_adim()
    test_erisim_engeli_plani_yok()
    test_bagimlilik_ihlali()
    test_e03_gecis_yoksa_basari_yok()
    test_e04_ve_belirsizlik_not_required_degil()
    test_gecersiz_kapatma_ulasilamaz()
    test_unknown_guvenli()
    test_unknown_diger_parcaya_yayilmaz()
    test_unknown_inceleme_durumu_degistirmez()
    test_zaten_dogru()
    test_coklu_yol_en_kisa_ve_deterministik()
    test_arama_siniri_ayri()
    test_uretim_recetesi_plan_kurmaz()
    test_gecersiz_hedef_reddedilir()
    print("mcra testleri gecti")


if __name__ == "__main__":
    main()
