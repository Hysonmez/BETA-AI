"""Verify. Temsilî kayıtlar skor değildir. Micro F1 üretilmez.

    py -3 tests/test_verify.py
"""

import copy
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from recovery.mcra import uretim_kapisi_acik
from recovery.verify import dogrula_plani


PARCALAR = ("shaft_1", "bearing_1", "washer_1", "circlip_1", "cover_1")
SINIF = {
    "shaft_1": (0, "shaft"),
    "bearing_1": (1, "bearing"),
    "washer_1": (2, "washer"),
    "circlip_1": (3, "circlip"),
    "cover_1": (4, "cover"),
}


def yukle(yol):
    return json.loads(Path(yol).read_text(encoding="utf-8"))


def temsil():
    return yukle(KOK / "tests" / "fixtures" / "assembly_recipe_mock.json")


def gercek():
    return yukle(KOK / "configs" / "assembly_recipe.json")


def hedef_tam():
    return {
        "shaft_1": "FULL",
        "bearing_1": "FULL",
        "washer_1": "FULL",
        "circlip_1": "MISSING",
        "cover_1": "MISSING",
    }


def plan(adres, hedef=None, durum="PLAN_FOUND"):
    eylem = durum == "PLAN_FOUND"
    adimlar = [{"step": 1, "action": "INSTALL", "part_id": "washer_1"}] if eylem else []
    return {
        "schema_version": "1.3.0",
        "session_id": "session_001",
        "decision_point_id": "T04",
        "plan_id": "plan_001",
        "status": durum,
        "cost_model": "UNIFORM_BFS",
        "addressed_error_codes": adres if eylem else [],
        "ordered_actions": adimlar,
        "operation_count": len(adimlar),
        "target_state": (hedef if hedef is not None else hedef_tam()) if eylem else {},
    }


def karar(durumlar, kodlar=None, nokta="T05", oturum="session_001", zaman=9000, risk=None):
    if kodlar is None:
        kodlar = []
    parcalar = []
    for part_id, (deger, gor) in durumlar.items():
        sinif_id, sinif_adi = SINIF[part_id]
        parcalar.append(
            {
                "part_id": part_id,
                "class_id": sinif_id,
                "class_name": sinif_adi,
                "assembly_state": deger,
                "visibility": gor,
            }
        )
    return {
        "schema_version": "1.3.0",
        "session_id": oturum,
        "decision_point_id": nokta,
        "frame_id": "frame_006",
        "timestamp_ms": zaman,
        "producer": "decision_engine",
        "experiment": "D",
        "parts": parcalar,
        "error_codes": kodlar,
        "findings": [
            {
                "error_code": kod,
                "part_id": "washer_1" if kod == "E01" else "bearing_1" if kod == "E02" else "cover_1",
                "rule_id": "R03",
                "explanation": "Temsilî test bulgusu.",
            }
            for kod in kodlar
        ],
        "risk": risk or ("VALID" if not kodlar else "FAULTY"),
        "blocked_actions": [],
    }


def durumlar(**ustune):
    taban = {
        "shaft_1": ("FULL", "VISIBLE"),
        "bearing_1": ("FULL", "VISIBLE"),
        "washer_1": ("FULL", "VISIBLE"),
        "circlip_1": ("MISSING", "VISIBLE"),
        "cover_1": ("MISSING", "VISIBLE"),
    }
    taban.update(ustune)
    return taban


def capa():
    return gozlem(olay="OBSERVE", nokta="T04", kare="frame_004", zaman=4000)


def kanit(*yeniler):
    return [capa(), *yeniler]


def gozlem(olay="RECHECK", nokta="T05", kare="frame_006", zaman=8800, gap=None, gor="VISIBLE", oturum="session_001"):
    parcalar = []
    for part_id in PARCALAR:
        sinif_id, sinif_adi = SINIF[part_id]
        olcu = gap if sinif_adi == "bearing" else None
        if gor != "VISIBLE":
            olcu = None
        parcalar.append(
            {
                "part_id": part_id,
                "class_id": sinif_id,
                "class_name": sinif_adi,
                "bbox": [10, 10, 20, 20] if gor == "VISIBLE" else None,
                "confidence": 0.9 if gor == "VISIBLE" else None,
                "visibility": gor,
                "gap_mm": olcu,
                "evidence_id": "ev_{0}".format(part_id),
            }
        )
    return {
        "schema_version": "1.3.0",
        "session_id": oturum,
        "decision_point_id": nokta,
        "frame_id": kare,
        "timestamp_ms": zaman,
        "source": "representative",
        "event_type": olay,
        "image": {"width": 320, "height": 320},
        "parts": parcalar,
    }


def test_basarili_duzeltme_skor_degildir():
    sonuc = dogrula_plani(temsil(), plan(["E01"]), kanit(gozlem()), karar(durumlar()), ortam="test")
    assert sonuc.mesaj["result"] == "SUCCESS"
    assert sonuc.mesaj["unresolved_errors"] == []
    assert sonuc.mesaj["decision_point_id"] == "T04"
    assert sonuc.mesaj["new_observation_ids"] == ["frame_006"]
    assert sonuc.gercek_basari is False
    assert sonuc.temsil is True
    assert sonuc.metrik_degil is True
    assert sonuc.hata_suruyor is False


def test_hata_surer_ve_yeni_hata():
    suren = dogrula_plani(
        temsil(),
        plan(["E01"]),
        kanit(gozlem()),
        karar(durumlar(washer_1=("MISSING", "VISIBLE")), ["E01"]),
        ortam="test",
    )
    assert suren.mesaj["result"] == "FAILED"
    assert suren.mesaj["unresolved_errors"] == ["E01"]
    assert suren.hata_suruyor is True
    assert suren.kanit_yetersiz is False
    yeni = dogrula_plani(
        temsil(),
        plan(["E01"]),
        kanit(gozlem(gap=1.8)),
        karar(durumlar(bearing_1=("PARTIAL", "VISIBLE")), ["E02"]),
        ortam="test",
    )
    assert yeni.mesaj["result"] == "UNVERIFIED"
    assert yeni.neden == "tolerans_dogrulanmadi"
    assert yeni.kanit_yetersiz is True
    assert yeni.hata_suruyor is False
    assert yeni.mesaj["unresolved_errors"] == []
    assert yeni.gercek_basari is False


def test_unknown_ve_olcusuz_basari_yok():
    bilinmeyen = dogrula_plani(
        temsil(),
        plan(["E01"]),
        kanit(gozlem(gor="UNKNOWN")),
        karar(durumlar(bearing_1=("UNKNOWN", "UNKNOWN"))),
        ortam="test",
    )
    assert bilinmeyen.mesaj["result"] == "UNVERIFIED"
    assert bilinmeyen.kanit_yetersiz is True
    assert bilinmeyen.hata_suruyor is False
    assert bilinmeyen.mesaj["unresolved_errors"] == []
    olcusuz = dogrula_plani(
        temsil(),
        plan(["E02"]),
        kanit(gozlem(gap=None)),
        karar(durumlar()),
        ortam="test",
    )
    assert olcusuz.mesaj["result"] == "UNVERIFIED"
    assert olcusuz.neden == "olcu_yok"
    assert olcusuz.hata_suruyor is False


def test_oturum_ve_eski_nokta_ve_eski_gozlem():
    yanlis = dogrula_plani(
        temsil(),
        plan(["E01"]),
        [gozlem(oturum="session_002")],
        karar(durumlar(), [], oturum="session_002"),
        ortam="test",
    )
    assert yanlis.neden == "oturum"
    assert yanlis.mesaj["result"] == "UNVERIFIED"
    eski = dogrula_plani(
        temsil(),
        plan(["E01"]),
        [gozlem(nokta="T04", kare="frame_004", zaman=4000)],
        karar(durumlar(), [], nokta="T04", zaman=4000),
        ortam="test",
    )
    assert eski.neden == "eski_karar_noktasi"
    yalniz_eski = dogrula_plani(
        temsil(),
        plan(["E01"]),
        [gozlem(nokta="T04", kare="frame_004", zaman=4000)],
        karar(durumlar()),
        ortam="test",
    )
    assert yalniz_eski.neden == "eski_gozlem"
    assert yalniz_eski.mesaj["result"] == "UNVERIFIED"
    assert yalniz_eski.gercek_basari is False


def test_sira_kaniti_ve_e04():
    sira = dogrula_plani(temsil(), plan(["E03"]), kanit(gozlem()), karar(durumlar()), ortam="test")
    assert sira.mesaj["result"] == "UNVERIFIED"
    assert sira.neden == "sira_kaniti_yok"
    assert sira.hata_suruyor is False
    e04_kanit = dogrula_plani(
        temsil(),
        plan(["E01"], hedef_tam()),
        kanit(gozlem()),
        karar(
            {
                "shaft_1": ("FULL", "VISIBLE"),
                "bearing_1": ("FULL", "VISIBLE"),
                "washer_1": ("FULL", "VISIBLE"),
                "circlip_1": ("FULL", "VISIBLE"),
                "cover_1": ("FULL", "VISIBLE"),
            },
            ["E04"],
            risk="UNVERIFIED",
        ),
        ortam="test",
    )
    assert e04_kanit.mesaj["result"] == "UNVERIFIED"
    assert e04_kanit.neden == "kapatma_kaniti_yok"
    assert e04_kanit.gercek_basari is False
    e04_hata = dogrula_plani(
        temsil(),
        plan(["E01"]),
        kanit(gozlem(olay="CLOSE")),
        karar(
            durumlar(washer_1=("MISSING", "VISIBLE"), cover_1=("FULL", "VISIBLE")),
            ["E04"],
            risk="UNVERIFIED",
        ),
        ortam="test",
    )
    assert e04_hata.mesaj["result"] == "FAILED"
    assert e04_hata.mesaj["unresolved_errors"] == ["E04"]
    assert e04_hata.yeni_hata is True
    assert e04_hata.gercek_basari is False


def test_gecersiz_plan_ve_uretim_recetesi():
    bozuk = dogrula_plani(temsil(), {"status": "PLAN_FOUND"}, kanit(gozlem()), karar(durumlar()), ortam="test")
    assert bozuk.mesaj is None
    assert bozuk.neden == "plan_gecersiz"
    assert bozuk.gercek_basari is False
    uretim = dogrula_plani(gercek(), plan(["E01"]), kanit(gozlem()), karar(durumlar()), ortam="production")
    assert uretim.mesaj["result"] == "UNVERIFIED"
    assert uretim.neden == "uretim_kapisi"
    assert uretim.gercek_basari is False
    assert uretim.temsil is False


def test_kronoloji_kimlikten_ayri():
    kimlik = dogrula_plani(temsil(), plan(["E01"]), [gozlem()], karar(durumlar()), ortam="test")
    assert kimlik.neden == "kronoloji_yok"
    assert kimlik.mesaj["result"] == "UNVERIFIED"
    assert kimlik.gercek_basari is False
    geri = dogrula_plani(
        temsil(),
        plan(["E01"]),
        kanit(gozlem(zaman=3000)),
        karar(durumlar(), zaman=9000),
        ortam="test",
    )
    assert geri.neden == "zaman_sirasi"
    assert geri.mesaj["result"] == "UNVERIFIED"
    sayi = dogrula_plani(
        temsil(),
        plan(["E02"]),
        kanit(gozlem(gap=1.8)),
        karar(durumlar()),
        ortam="test",
    )
    assert sayi.neden == "tolerans_dogrulanmadi"
    assert sayi.mesaj["result"] == "UNVERIFIED"
    bos = dogrula_plani(temsil(), None, kanit(gozlem()), karar(durumlar()), ortam="test")
    assert bos.mesaj is None
    assert bos.neden == "plan_yok"
    assert bos.gercek_basari is False


def test_tolerans_karsilastirici_ve_sira():
    """limit 1 bellek içi karşılaştırıcıdır. Ölçülmüş montaj limiti değildir."""
    uygun = dogrula_plani(
        sentetik(1),
        plan(["E02"]),
        kanit(gozlem(gap=1)),
        karar(durumlar()),
        ortam="test",
    )
    assert uretim_kapisi_acik(sentetik(1))
    assert uygun.mesaj["result"] == "SUCCESS"
    assert uygun.gercek_basari is False
    assert uygun.temsil is False
    ihlal = dogrula_plani(
        sentetik(1),
        plan(["E02"]),
        kanit(gozlem(gap=2)),
        karar(durumlar()),
        ortam="test",
    )
    assert ihlal.mesaj["result"] == "FAILED"
    assert ihlal.neden == "tolerans_ihlali"
    assert ihlal.mesaj["unresolved_errors"] == ["E02"]
    assert ihlal.hata_suruyor is True
    assert ihlal.gercek_basari is False
    adimlar = [
        {"step": 1, "action": "INSTALL", "part_id": "bearing_1"},
        {"step": 2, "action": "REMOVE", "part_id": "washer_1"},
        {"step": 3, "action": "INSTALL", "part_id": "washer_1"},
    ]
    duzgun = dogrula_plani(
        temsil(),
        plan_e03(adimlar),
        kanit(
            gozlem(olay="INSTALL", nokta="T05", kare="frame_005", zaman=5000),
            gozlem(olay="REMOVE", nokta="T06", kare="frame_006", zaman=6000),
            gozlem(olay="INSTALL", nokta="T08", kare="frame_008", zaman=7000),
        ),
        karar(durumlar(), nokta="T08", zaman=8000),
        ortam="test",
    )
    assert duzgun.mesaj["result"] == "SUCCESS"
    assert duzgun.gercek_basari is False
    bag = dogrula_plani(
        temsil(),
        plan_e03(
            [
                {"step": 1, "action": "REMOVE", "part_id": "washer_1"},
                {"step": 2, "action": "INSTALL", "part_id": "washer_1"},
            ]
        ),
        kanit(
            gozlem(olay="REMOVE", nokta="T05", kare="frame_005", zaman=5000),
            gozlem(olay="INSTALL", nokta="T08", kare="frame_008", zaman=7000),
        ),
        karar(durumlar(bearing_1=("MISSING", "VISIBLE")), nokta="T08", zaman=8000),
        ortam="test",
    )
    assert bag.mesaj["result"] == "UNVERIFIED"
    assert bag.neden == "bagimlilik_sirasi"
    assert bag.gercek_basari is False


def sentetik(limit):
    """Yalnız bellek içi karşılaştırıcı. Diske yazılmaz ve ölçülmüş limit değildir."""
    recete = copy.deepcopy(temsil())
    recete["role"] = "production"
    recete["recipe_id"] = "sentetik-kapi"
    recete["description"] = "Bellek içi kapı denemesi. Ölçülmüş mekanik limit değildir."
    recete["production_plan_allowed"] = True
    recete["verification"]["status"] = "VERIFIED"
    for bayrak in (
        "sequence_verified",
        "dependencies_verified",
        "access_verified",
        "install_remove_verified",
        "tolerances_measured",
        "close_preconditions_verified",
    ):
        recete["verification"][bayrak] = True
    recete["sequence"]["status"] = "VERIFIED"
    for alan in ("dependencies", "access_constraints", "operations", "close_preconditions"):
        for kayit in recete[alan]:
            kayit["status"] = "VERIFIED"
    olcu = recete["geometry_requirements"][0]
    olcu["tolerance_mm"] = limit
    olcu["comparator"] = "lte"
    olcu["status"] = "MEASURED"
    return recete


def plan_e03(adimlar):
    return {
        "schema_version": "1.3.0",
        "session_id": "session_001",
        "decision_point_id": "T04",
        "plan_id": "plan_001",
        "status": "PLAN_FOUND",
        "cost_model": "UNIFORM_BFS",
        "addressed_error_codes": ["E03"],
        "ordered_actions": adimlar,
        "operation_count": len(adimlar),
        "target_state": {
            "shaft_1": "FULL",
            "bearing_1": "FULL",
            "washer_1": "FULL",
            "circlip_1": "MISSING",
            "cover_1": "MISSING",
        },
    }


def main():
    test_basarili_duzeltme_skor_degildir()
    test_hata_surer_ve_yeni_hata()
    test_unknown_ve_olcusuz_basari_yok()
    test_oturum_ve_eski_nokta_ve_eski_gozlem()
    test_sira_kaniti_ve_e04()
    test_gecersiz_plan_ve_uretim_recetesi()
    test_kronoloji_kimlikten_ayri()
    test_tolerans_karsilastirici_ve_sira()
    print("verify testleri gecti")


if __name__ == "__main__":
    main()
