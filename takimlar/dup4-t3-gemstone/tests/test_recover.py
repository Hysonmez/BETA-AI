"""Recover entegrasyonu. Temsilî reçete skor değildir.

    py -3 tests/test_recover.py
"""

import copy
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from recovery.recover import gecisleri_dogrula, kurtar
from recovery.state import AssemblyState
from recovery.state_graph import Kenar


PARCALAR = ("shaft_1", "bearing_1", "washer_1", "circlip_1", "cover_1")
SINIF = {
    "shaft_1": (0, "shaft", "shaft_seat"),
    "bearing_1": (1, "bearing", "bearing_seat"),
    "washer_1": (2, "washer", "washer_seat"),
    "circlip_1": (3, "circlip", "circlip_seat"),
    "cover_1": (4, "cover", "cover_seat"),
}


def yukle(yol):
    return json.loads(Path(yol).read_text(encoding="utf-8"))


def temsil():
    return yukle(KOK / "tests" / "fixtures" / "assembly_recipe_mock.json")


def karar(durumlar, bulgular, kodlar, risk="FAULTY"):
    kayit = copy.deepcopy(yukle(KOK / "examples" / "decision.json"))
    parcalar = []
    for part_id in PARCALAR:
        sinif_id, sinif_adi, bolge = SINIF[part_id]
        deger = durumlar[part_id]
        gor = "UNKNOWN" if deger == "UNKNOWN" else "VISIBLE"
        parcalar.append(
            {
                "part_id": part_id,
                "region_id": bolge,
                "class_id": sinif_id,
                "class_name": sinif_adi,
                "assembly_state": deger,
                "visibility": gor,
                "evidence_ids": ["ev_{0}".format(part_id)],
            }
        )
    kayit["parts"] = parcalar
    kayit["findings"] = [
        {
            "error_code": bulgu["error_code"],
            "part_id": bulgu["part_id"],
            "rule_id": "R03",
            "explanation": "Temsilî test bulgusu.",
        }
        for bulgu in bulgular
    ]
    kayit["error_codes"] = kodlar
    kayit["risk"] = risk
    kayit["blocked_actions"] = []
    return kayit


def taban(**degerler):
    durumlar = {part_id: "MISSING" for part_id in PARCALAR}
    durumlar.update(degerler)
    return durumlar


def test_ornek_karar_mesaji():
    recete = temsil()
    kayit = yukle(KOK / "examples" / "decision.json")
    sonuc = kurtar(recete, kayit, ortam="test", plan_id="plan_test")
    assert sonuc.temsil
    assert sonuc.mesaj["session_id"] == kayit["session_id"]
    assert sonuc.mesaj["decision_point_id"] == kayit["decision_point_id"]
    assert sonuc.mesaj["status"] == "PLAN_FOUND"
    assert sonuc.mesaj["cost_model"] == "UNIFORM_BFS"
    assert [(adim["action"], adim["part_id"]) for adim in sonuc.mesaj["ordered_actions"]] == [
        ("ADJUST", "bearing_1"),
        ("REMOVE", "circlip_1"),
        ("INSTALL", "washer_1"),
        ("INSTALL", "circlip_1"),
    ]
    assert sonuc.mesaj["target_state"]["cover_1"] == "MISSING"
    assert sonuc.mesaj["addressed_error_codes"] == ["E01", "E02"]
    assert "E04" not in sonuc.mesaj["addressed_error_codes"]
    assert sonuc.montaj_dogrulandi is False
    assert sonuc.montaj_tamamlandi is False
    assert sonuc.cozum_yok is False
    assert all(olcu["tolerance_mm"] is None for olcu in recete["geometry_requirements"])


def test_e03_recete_gecidi_ve_eksik_gecit():
    pul = kurtar(
        temsil(),
        karar(taban(shaft_1="FULL", washer_1="FULL"), [{"error_code": "E03", "part_id": "washer_1"}], ["E03"]),
        ortam="test",
    )
    assert [(adim["action"], adim["part_id"]) for adim in pul.mesaj["ordered_actions"]] == [
        ("REMOVE", "washer_1"),
        ("INSTALL", "bearing_1"),
        ("INSTALL", "washer_1"),
    ]
    assert pul.mesaj["target_state"]["circlip_1"] == "MISSING"
    assert pul.mesaj["target_state"]["cover_1"] == "MISSING"
    segman = kurtar(
        temsil(),
        karar(
            taban(shaft_1="FULL", bearing_1="FULL", circlip_1="FULL"),
            [{"error_code": "E03", "part_id": "circlip_1"}],
            ["E03"],
        ),
        ortam="test",
    )
    assert segman.mesaj["status"] == "PLAN_FOUND"
    assert [(adim["action"], adim["part_id"]) for adim in segman.mesaj["ordered_actions"]] == [
        ("REMOVE", "circlip_1"),
        ("INSTALL", "washer_1"),
        ("INSTALL", "circlip_1"),
    ]
    assert segman.montaj_dogrulandi is False
    kapali = kurtar(
        temsil(),
        karar(
            taban(shaft_1="FULL", bearing_1="FULL", circlip_1="FULL", cover_1="FULL"),
            [{"error_code": "E03", "part_id": "circlip_1"}],
            ["E03"],
        ),
        ortam="test",
    )
    assert kapali.mesaj["status"] == "NO_VALID_PLAN"
    assert kapali.neden == "e03_kanit_yok"
    assert kapali.cozum_yok is True
    assert kapali.montaj_dogrulandi is False


def test_e04_dogrulanmis_sayilmaz():
    tam = {part_id: "FULL" for part_id in PARCALAR}
    sonuc = kurtar(
        temsil(),
        karar(tam, [{"error_code": "E04", "part_id": "cover_1"}], ["E04"], risk="UNVERIFIED"),
        ortam="test",
    )
    assert sonuc.mesaj is None
    assert sonuc.neden == "e04_kanit_yok"
    assert sonuc.cozum_yok is False
    assert sonuc.montaj_dogrulandi is False
    assert sonuc.montaj_tamamlandi is False
    assert sonuc.arama_durumu != "NOT_REQUIRED"


def test_arama_siniri_kanit_degildir():
    kayit = yukle(KOK / "examples" / "decision.json")
    sonuc = kurtar(temsil(), kayit, ortam="test", dugum_siniri=1)
    assert sonuc.mesaj is None
    assert sonuc.arama_durumu == "ARAMA_SINIRI"
    assert sonuc.cozum_yok is False
    assert sonuc.arama_tamam is False


def test_uretim_kapisi_ve_gecersiz_karar():
    ornek = yukle(KOK / "examples" / "decision.json")
    uretim = kurtar(yukle(KOK / "configs" / "assembly_recipe.json"), ornek, ortam="production")
    assert uretim.mesaj is None
    assert uretim.neden == "uretim_kapisi"
    assert uretim.cozum_yok is False
    bozuk = copy.deepcopy(ornek)
    bozuk["parts"][0]["visibility"] = "OCCLUDED"
    bozuk["parts"][0]["assembly_state"] = "FULL"
    ret = kurtar(temsil(), bozuk, ortam="test")
    assert ret.mesaj is None
    assert ret.neden == "karar_gecersiz"
    assert ret.cozum_yok is False


def test_kapatma_gecidi_yeniden_denetlenir():
    baslangic = AssemblyState.olustur({part_id: "MISSING" for part_id in PARCALAR})
    sahte = Kenar("CLOSE", "cover_1", "cover_seat", "FULL", 1)
    assert gecisleri_dogrula(temsil(), baslangic, (sahte,)) is False


def test_belirsizlikte_not_required_yok():
    durumlar = {part_id: "FULL" for part_id in PARCALAR}
    durumlar["cover_1"] = "UNKNOWN"
    sonuc = kurtar(temsil(), karar(durumlar, [], []), ortam="test")
    assert sonuc.neden == "belirsiz"
    assert sonuc.mesaj is None
    assert sonuc.arama_durumu != "NOT_REQUIRED"


def main():
    test_ornek_karar_mesaji()
    test_e03_recete_gecidi_ve_eksik_gecit()
    test_e04_dogrulanmis_sayilmaz()
    test_arama_siniri_kanit_degildir()
    test_uretim_kapisi_ve_gecersiz_karar()
    test_kapatma_gecidi_yeniden_denetlenir()
    test_belirsizlikte_not_required_yok()
    print("recover testleri gecti")


if __name__ == "__main__":
    main()
