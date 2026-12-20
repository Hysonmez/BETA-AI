"""MCRA, Recover ve Verify zinciri. Temsilî kayıt skor değildir.

    py -3 tests/test_recovery_pipeline.py
"""

import copy
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from recovery.recover import kurtar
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


def ornek_karar():
    return yukle(KOK / "examples" / "decision.json")


def ornek_gozlem():
    return yukle(KOK / "examples" / "observation.json")


def durum_yaz(kayit, durumlar):
    for parca in kayit["parts"]:
        parca["assembly_state"] = durumlar[parca["part_id"]]
        parca["visibility"] = "UNKNOWN" if durumlar[parca["part_id"]] == "UNKNOWN" else "VISIBLE"


def bulgu_yaz(kayit, kodlar):
    ornekler = {bulgu["error_code"]: bulgu for bulgu in ornek_karar()["findings"]}
    kayit["error_codes"] = kodlar
    kayit["findings"] = []
    for kod in kodlar:
        if kod in ornekler:
            kayit["findings"].append(copy.deepcopy(ornekler[kod]))
            continue
        kayit["findings"].append(
            {
                "error_code": kod,
                "part_id": "washer_1" if kod == "E03" else "cover_1",
                "rule_id": "R03",
                "explanation": "Temsilî test bulgusu.",
            }
        )
    kayit["risk"] = "VALID" if not kodlar else "FAULTY"
    kayit["blocked_actions"] = [] if not kodlar else kayit.get("blocked_actions") or []


def karar_uret(durumlar, kodlar, nokta="T05", zaman=9000):
    kayit = copy.deepcopy(ornek_karar())
    durum_yaz(kayit, durumlar)
    bulgu_yaz(kayit, kodlar)
    kayit["decision_point_id"] = nokta
    kayit["frame_id"] = "frame_006"
    kayit["timestamp_ms"] = zaman
    return kayit


def taban(**ustune):
    durumlar = {
        "shaft_1": "FULL",
        "bearing_1": "FULL",
        "washer_1": "MISSING",
        "circlip_1": "FULL",
        "cover_1": "MISSING",
    }
    durumlar.update(ustune)
    return durumlar


def gozlem(olay, nokta, kare, zaman, gap=None):
    parcalar = []
    for part_id in PARCALAR:
        sinif_id, sinif_adi = SINIF[part_id]
        parcalar.append(
            {
                "part_id": part_id,
                "class_id": sinif_id,
                "class_name": sinif_adi,
                "bbox": [10, 10, 20, 20],
                "confidence": 0.9,
                "visibility": "VISIBLE",
                "gap_mm": gap if sinif_adi == "bearing" else None,
                "evidence_id": "ev_{0}".format(part_id),
            }
        )
    return {
        "schema_version": "1.3.0",
        "session_id": "session_001",
        "decision_point_id": nokta,
        "frame_id": kare,
        "timestamp_ms": zaman,
        "source": "representative",
        "event_type": olay,
        "image": {"width": 320, "height": 320},
        "parts": parcalar,
    }


def sentetik(limit):
    """Bellek içi karşılaştırıcı. Diske yazılmaz ve ölçülmüş limit değildir."""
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


def test_e01_zinciri_skor_degildir():
    ilk = karar_uret(taban(), ["E01"], nokta="T04", zaman=4000)
    kurtarma = kurtar(temsil(), ilk, ortam="test", plan_id="plan_001")
    assert kurtarma.mesaj["status"] == "PLAN_FOUND"
    assert [(adim["action"], adim["part_id"]) for adim in kurtarma.mesaj["ordered_actions"]] == [
        ("REMOVE", "circlip_1"),
        ("INSTALL", "washer_1"),
        ("INSTALL", "circlip_1"),
    ]
    assert kurtarma.mesaj["addressed_error_codes"] == ["E01"]
    assert kurtarma.montaj_dogrulandi is False
    sonuc = dogrula_plani(
        temsil(),
        kurtarma.mesaj,
        [ornek_gozlem(), gozlem("INSTALL", "T05", "frame_006", 8000)],
        karar_uret(taban(washer_1="FULL"), []),
        ortam="test",
    )
    assert sonuc.mesaj["result"] == "SUCCESS"
    assert sonuc.mesaj["decision_point_id"] == "T04"
    assert sonuc.mesaj["new_observation_ids"] == ["frame_006"]
    assert sonuc.mesaj["unresolved_errors"] == []
    assert sonuc.gercek_basari is False
    assert sonuc.temsil is True
    assert sonuc.metrik_degil is True


def test_ornek_karar_toleranssiz_basari_degildir():
    kurtarma = kurtar(temsil(), ornek_karar(), ortam="test", plan_id="plan_001")
    assert kurtarma.mesaj["status"] == "PLAN_FOUND"
    assert kurtarma.mesaj["addressed_error_codes"] == ["E01", "E02"]
    assert [(adim["action"], adim["part_id"]) for adim in kurtarma.mesaj["ordered_actions"]] == [
        ("ADJUST", "bearing_1"),
        ("REMOVE", "circlip_1"),
        ("INSTALL", "washer_1"),
        ("INSTALL", "circlip_1"),
    ]
    sonuc = dogrula_plani(
        temsil(),
        kurtarma.mesaj,
        [ornek_gozlem(), gozlem("RECHECK", "T05", "frame_006", 8000, gap=1.8)],
        karar_uret(taban(bearing_1="FULL", washer_1="FULL"), []),
        ortam="test",
    )
    assert sonuc.mesaj["result"] == "UNVERIFIED"
    assert sonuc.neden == "tolerans_dogrulanmadi"
    assert sonuc.kanit_yetersiz is True
    assert sonuc.gercek_basari is False
    assert sonuc.metrik_degil is True
    assert all(olcu["tolerance_mm"] is None for olcu in temsil()["geometry_requirements"])


def test_zaman_tolerans_kanit_hata_ve_recete():
    ilk = karar_uret(taban(), ["E01"], nokta="T04", zaman=4000)
    plan = kurtar(temsil(), ilk, ortam="test", plan_id="plan_001").mesaj
    geri = dogrula_plani(
        temsil(),
        plan,
        [ornek_gozlem(), gozlem("INSTALL", "T05", "frame_006", 3000)],
        karar_uret(taban(washer_1="FULL"), [], zaman=9000),
        ortam="test",
    )
    assert geri.neden == "zaman_sirasi"
    assert geri.mesaj["result"] == "UNVERIFIED"
    suren = dogrula_plani(
        temsil(),
        plan,
        [ornek_gozlem(), gozlem("RECHECK", "T05", "frame_006", 8000)],
        karar_uret(taban(), ["E01"]),
        ortam="test",
    )
    assert suren.mesaj["result"] == "FAILED"
    assert suren.mesaj["unresolved_errors"] == ["E01"]
    assert suren.hata_suruyor is True
    e02 = karar_uret(taban(washer_1="FULL", bearing_1="PARTIAL"), ["E02"], nokta="T04", zaman=4000)
    olculu = kurtar(sentetik(1), e02, ortam="test", plan_id="plan_e02")
    assert olculu.mesaj["status"] == "PLAN_FOUND"
    assert olculu.mesaj["addressed_error_codes"] == ["E02"]
    ihlal = dogrula_plani(
        sentetik(1),
        olculu.mesaj,
        [ornek_gozlem(), gozlem("RECHECK", "T05", "frame_006", 8000, gap=2)],
        karar_uret(taban(washer_1="FULL", bearing_1="FULL"), []),
        ortam="test",
    )
    assert ihlal.mesaj["result"] == "FAILED"
    assert ihlal.neden == "tolerans_ihlali"
    assert ihlal.gercek_basari is False
    e03 = karar_uret(
        taban(bearing_1="MISSING", washer_1="FULL", circlip_1="MISSING"),
        ["E03"],
        nokta="T04",
        zaman=4000,
    )
    sira_plani = kurtar(temsil(), e03, ortam="test", plan_id="plan_e03")
    assert [(adim["action"], adim["part_id"]) for adim in sira_plani.mesaj["ordered_actions"]] == [
        ("REMOVE", "washer_1"),
        ("INSTALL", "bearing_1"),
        ("INSTALL", "washer_1"),
    ]
    eksik = dogrula_plani(
        temsil(),
        sira_plani.mesaj,
        [ornek_gozlem(), gozlem("RECHECK", "T05", "frame_006", 8000)],
        karar_uret(taban(washer_1="FULL", circlip_1="MISSING"), []),
        ortam="test",
    )
    assert eksik.mesaj["result"] == "UNVERIFIED"
    assert eksik.neden == "sira_kaniti_yok"
    kapali = kurtar(gercek(), ornek_karar(), ortam="production")
    assert kapali.mesaj is None
    assert kapali.neden == "uretim_kapisi"
    yok = dogrula_plani(gercek(), kapali.mesaj, [ornek_gozlem()], karar_uret(taban(washer_1="FULL"), []))
    assert yok.mesaj is None
    assert yok.neden == "plan_yok"
    assert yok.gercek_basari is False
    sahte = dogrula_plani(gercek(), plan, [ornek_gozlem(), gozlem("INSTALL", "T05", "frame_006", 8000)], karar_uret(taban(washer_1="FULL"), []))
    assert sahte.mesaj["result"] == "UNVERIFIED"
    assert sahte.neden == "uretim_kapisi"
    assert sahte.gercek_basari is False


def main():
    test_e01_zinciri_skor_degildir()
    test_ornek_karar_toleranssiz_basari_degildir()
    test_zaman_tolerans_kanit_hata_ve_recete()
    print("recovery zinciri testleri gecti")


if __name__ == "__main__":
    main()
