"""Operatör onaylı kısmi rulman. Geliştirme yolu; ölçüm ve resmî skor değildir.

    py -3 tests/test_operator_onay.py
"""

import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from app import KararBaglanti
from decision.operator_onay import kismi_rulman, onay_kaydi
from evaluation.mantik import PARCALAR, _gozlem, _test_recetesi
from recovery.recover import kurtar
from recovery.verify import dogrula_plani


def _recete():
    """Doğrulanmış temsilî reçete. Tolerans ölçülmedi; 0,5 mm sabiti de yazılmaz."""
    recete = _test_recetesi()
    recete["verification"] = {
        "status": "VERIFIED",
        "sequence_verified": False,
        "dependencies_verified": False,
        "access_verified": False,
        "install_remove_verified": False,
        "tolerances_measured": False,
        "close_preconditions_verified": False,
    }
    return recete


def _karar(recete, durum=None, oturum="onay"):
    durum = durum or {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}
    bag = KararBaglanti(recete)
    bag.karar(_gozlem("T01", 1000, durum, oturum=oturum))
    ikinci = _gozlem("T02", 3000, durum, oturum=oturum)
    return ikinci, bag.karar(ikinci)


def _rulman(karar):
    return next(parca for parca in karar["parts"] if parca["part_id"] == "bearing_1")


def test_onaysiz_e02_yazilmaz():
    _, karar = _karar(_recete())
    assert karar["error_codes"] == []
    assert _rulman(karar)["assembly_state"] == "FULL"


def test_onay_e02_ve_ayar_plani_yazar():
    recete = _recete()
    gozlem, karar = _karar(recete)
    yeni, neden = kismi_rulman(recete, karar, onay_kaydi(karar, "insan_onay_T02"))
    assert neden is None
    assert yeni["error_codes"] == ["E02"]
    assert yeni["risk"] == "FAULTY"
    assert _rulman(yeni)["assembly_state"] == "PARTIAL"
    assert "insan_onay_T02" in yeni["findings"][0]["evidence_ids"]
    assert "ölçülmedi" in yeni["findings"][0]["explanation"]
    assert all(parca.get("gap_mm") is None for parca in gozlem["parts"])
    assert karar["error_codes"] == []
    kurtarma = kurtar(recete, yeni, ortam="test", plan_id="plan_onay")
    assert kurtarma.mesaj["status"] == "PLAN_FOUND"
    adimlar = [adim["action"] + ":" + adim["part_id"] for adim in kurtarma.mesaj["ordered_actions"]]
    assert adimlar == ["ADJUST:bearing_1"]


def test_onay_verify_basarisi_degildir():
    """Ayar sonrası yeni kareler ölçü taşımaz. Verify SUCCESS yazmaz."""
    recete = _recete()
    _, karar = _karar(recete)
    yeni, _ = kismi_rulman(recete, karar, onay_kaydi(karar, "insan_onay_T02"))
    kurtarma = kurtar(recete, yeni, ortam="test", plan_id="plan_onay")
    durum = {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}
    bag = KararBaglanti(recete)
    ara = _gozlem("T03", 8000, durum, "RECHECK", oturum="onay")
    son = _gozlem("T04", 9000, durum, "RECHECK", oturum="onay")
    bag.karar(ara)
    sonraki = bag.karar(son)
    dogrulama = dogrula_plani(recete, kurtarma.mesaj, [ara, son], sonraki, ortam="test")
    assert dogrulama.mesaj["result"] == "UNVERIFIED"
    assert dogrulama.gercek_basari is False


def test_uretim_recetesinde_kapali():
    recete = json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))
    _, karar = _karar(_recete())
    ayni, neden = kismi_rulman(recete, karar, onay_kaydi(karar, "insan_onay_T02"))
    assert neden == "uretim_recetesi"
    assert ayni is karar


def test_insan_disi_onay_reddedilir():
    recete = _recete()
    _, karar = _karar(recete)
    onay = onay_kaydi(karar, "model_T02")
    onay["kaynak"] = "model"
    assert kismi_rulman(recete, karar, onay)[1] == "insan_onayi_yok"


def test_gorunmeyen_rulman_onaylanmaz():
    recete = _recete()
    durum = {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}
    durum["bearing_1"] = "OCCLUDED"
    _, karar = _karar(recete, durum)
    assert kismi_rulman(recete, karar, onay_kaydi(karar, "insan_onay_T02"))[1] == "rulman_gorunur_degil"


def test_baska_karar_noktasi_reddedilir():
    recete = _recete()
    _, karar = _karar(recete)
    onay = onay_kaydi(karar, "insan_onay_T01")
    onay["decision_point_id"] = "T01"
    assert kismi_rulman(recete, karar, onay)[1] == "karar_noktasi_uyusmuyor"


if __name__ == "__main__":
    test_onaysiz_e02_yazilmaz()
    test_onay_e02_ve_ayar_plani_yazar()
    test_onay_verify_basarisi_degildir()
    test_uretim_recetesinde_kapali()
    test_insan_disi_onay_reddedilir()
    test_gorunmeyen_rulman_onaylanmaz()
    test_baska_karar_noktasi_reddedilir()
    print("operator onay testleri gecti")
