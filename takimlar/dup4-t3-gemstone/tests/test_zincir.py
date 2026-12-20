"""Karar zinciri, DAMA ve ek senaryolar. Resmî skor değildir.

    py -3 tests/test_zincir.py
"""

import json
import sys
import tempfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from app import KararBaglanti
from core.init import UygulamaHatasi
from decision.dama import hafiza_ac, isle, kanit_penceresi
from evaluation.mantik import _gozlem
from evaluation.sentetik import olc, olc_ek
from evaluation.test_recetesi import kontrollu_kapi, test_recetesi
from recovery.recover import kurtar
from recovery.verify import dogrula_plani
from vision.fiziksel_kayit import baslat, bitir, tekrar_oynat


PARCALAR = (
    ("shaft_1", 0, "shaft", "shaft_seat"),
    ("bearing_1", 1, "bearing", "bearing_seat"),
    ("washer_1", 2, "washer", "washer_seat"),
    ("circlip_1", 3, "circlip", "circlip_seat"),
    ("cover_1", 4, "cover", "cover_seat"),
)


def test_recheck_yeni_kanit():
    recete = test_recetesi()
    bos = {
        "shaft_1": "VISIBLE",
        "bearing_1": "VISIBLE",
        "washer_1": "BOS",
        "circlip_1": "UNKNOWN",
        "cover_1": "UNKNOWN",
    }
    dolu = dict(bos)
    dolu["washer_1"] = "VISIBLE"
    bag = KararBaglanti(recete)
    bag.karar(_gozlem("T01", 1000, bos, "OBSERVE", "recheck"))
    hatali = bag.karar(_gozlem("T02", 3000, bos, "OBSERVE", "recheck"))
    assert hatali["error_codes"] == ["E01"]
    ara = bag.karar(_gozlem("T03", 7000, dolu, "RECHECK", "recheck"))
    assert ara["parts"][2]["assembly_state"] == "UNKNOWN"
    assert ara["error_codes"] == []
    son = bag.karar(_gozlem("T04", 9000, dolu, "RECHECK", "recheck"))
    assert son["parts"][2]["assembly_state"] == "FULL"
    assert son["error_codes"] == []
    assert kanit_penceresi(bag.hafiza)[0]["event_type"] == "RECHECK"


def test_yeni_oturum_bellegi_siler():
    recete = test_recetesi()
    bag = KararBaglanti(recete)
    gorunen = {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}
    bag.karar(_gozlem("T01", 1000, gorunen, "OBSERVE", "eski"))
    try:
        bag.karar(_gozlem("T02", 2000, gorunen, "OBSERVE", "yeni"))
    except UygulamaHatasi as exc:
        assert exc.kod == "oturum_farkli"
    else:
        raise AssertionError("oturum_farkli")
    bag.yeni_oturum()
    karar = bag.karar(_gozlem("T01", 1000, gorunen, "OBSERVE", "yeni"))
    assert karar["session_id"] == "yeni"
    assert bag.hafiza["history"][0]["decision_point_id"] == "T01"
    assert len(bag.hafiza["history"]) == 1


def test_celiski_unknown():
    recete = kontrollu_kapi(sira=True)
    recete["sequence"] = {"status": "VERIFIED", "part_ids": ["washer_1"]}
    bag = KararBaglanti(recete)
    dolu = {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}
    bos = dict(dolu)
    bos["washer_1"] = "BOS"
    bag.karar(_gozlem("T01", 1000, dolu, "OBSERVE", "celiski"))
    karar = bag.karar(_gozlem("T02", 3000, bos, "OBSERVE", "celiski"))
    assert karar["parts"][2]["assembly_state"] == "UNKNOWN"
    assert karar["error_codes"] == []


def test_ek_senaryolar_ve_uretim_sifir():
    rapor = olc()
    assert rapor["deneyler"]["C"]["micro_f1"] == 1
    uretim = json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))
    sifir = olc(recete=uretim)
    assert sifir["deneyler"]["C"]["tp"] == 0
    assert sifir["deneyler"]["C"]["fn"] == 4
    assert sifir["deneyler"]["C"]["micro_f1"] == 0
    ek = {kayit["session_id"]: kayit for kayit in olc_ek()}
    assert ek["session_ortulu"]["karar"][-1] == []
    assert ek["session_ortulu"]["assembly_state"][-1][2] == "UNKNOWN"
    assert ek["session_tolerans"]["karar"][-1] == ["E02"]
    assert ek["session_erken_kapatma"]["karar"][-1] == ["E03", "E04"]
    assert ek["session_duzeltme_basarisiz"]["karar"][-1] == ["E01"]
    assert ek["session_duzeltme_basarisiz"]["dogrulama_sonuc"] == "FAILED"


def test_e04_erken_kapatma_plani():
    recete = kontrollu_kapi(kapat=True)
    durum = {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}
    durum["shaft_1"] = "BOS"
    bag = KararBaglanti(recete)
    bag.karar(_gozlem("T01", 1000, durum, "OBSERVE", "e04plan"))
    karar = bag.karar(_gozlem("T02", 3000, durum, "CLOSE", "e04plan"))
    assert "E04" in karar["error_codes"]
    plan = kurtar(recete, karar, ortam="test", plan_id="plan_e04")
    assert plan.mesaj["status"] == "PLAN_FOUND"
    eylemler = [adim["action"] for adim in plan.mesaj["ordered_actions"]]
    assert "REMOVE" in eylemler
    assert "CLOSE" in eylemler
    assert "E04" in plan.mesaj["addressed_error_codes"]


def test_fiziksel_oynatma_bayraksiz():
    with tempfile.TemporaryDirectory() as klasor:
        oturum = baslat(klasor, "toplama_002")
        kayit = tekrar_oynat(oturum)
        assert kayit["physical_data_collected"] is False
        assert kayit["kareler"] == []
        biten = bitir(oturum)
        assert biten["physical_data_collected"] is False
        assert biten["bitis_ms"] is not None


def test_ayni_kare_hala_tek():
    hafiza = hafiza_ac("kare")
    gozlem = _gozlem("T01", 1000, {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}, "OBSERVE", "kare")
    isle(hafiza, gozlem)
    isle(hafiza, gozlem)
    assert hafiza["processed"] == ["T01"]


if __name__ == "__main__":
    test_recheck_yeni_kanit()
    test_yeni_oturum_bellegi_siler()
    test_celiski_unknown()
    test_ek_senaryolar_ve_uretim_sifir()
    test_e04_erken_kapatma_plani()
    test_fiziksel_oynatma_bayraksiz()
    test_ayni_kare_hala_tek()
    print("zincir testleri gecti")
