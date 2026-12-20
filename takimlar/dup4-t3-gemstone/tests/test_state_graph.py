"""Durum grafiği. Kenarlar tests/fixtures/assembly_recipe_mock.json içindeki temsilî kurallardır.

Bu dosya fiziksel doğrulama veya yarışma skoru değildir.

    py -3 tests/test_state_graph.py
"""

import copy
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from recovery.state import AssemblyState
from recovery.state_graph import bolge_acik, gecerli_kenarlar, uygula


PARCALAR = ("shaft_1", "bearing_1", "washer_1", "circlip_1", "cover_1")


def yukle():
    yol = KOK / "tests" / "fixtures" / "assembly_recipe_mock.json"
    return json.loads(yol.read_text(encoding="utf-8"))


def durum(**degerler):
    taban = {part_id: "MISSING" for part_id in PARCALAR}
    taban.update(degerler)
    return AssemblyState.olustur(taban)


def test_durum_degismez_ve_ayni_anahtar():
    ilk = durum(shaft_1="FULL")
    assert hash(ilk) == hash(ilk)
    diger = ilk.degistir("shaft_1", "MISSING")
    assert diger != ilk
    assert ilk.durum("shaft_1") == "FULL"
    gorunen = AssemblyState.olustur(
        {part_id: "MISSING" for part_id in PARCALAR},
        {part_id: "OCCLUDED" for part_id in PARCALAR},
    )
    assert gorunen != durum()
    assert gorunen.gorunurluk("shaft_1") == "OCCLUDED"


def test_gorunurluk_montajdan_ayri():
    taban = {part_id: "MISSING" for part_id in PARCALAR}
    gorunen = AssemblyState.olustur(taban, "VISIBLE")
    ortulu = AssemblyState.olustur(taban, "OCCLUDED")
    assert gorunen.durum("shaft_1") == ortulu.durum("shaft_1") == "MISSING"
    assert gorunen.gorunurluk("shaft_1") == "VISIBLE"
    assert ortulu.gorunurluk("shaft_1") == "OCCLUDED"
    assert gorunen != ortulu
    assert gorunen.degistir("bearing_1", "FULL").gorunurluk("shaft_1") == "VISIBLE"
    assert gorunen.degistir("bearing_1", "FULL").durum("bearing_1") == "FULL"


def test_unknown_varsayilmaz():
    kayit = durum(bearing_1="UNKNOWN")
    assert kayit.durum("bearing_1") == "UNKNOWN"
    assert kayit.durum("bearing_1") not in ("FULL", "MISSING")
    eksik = AssemblyState.karardan({"parts": []}, PARCALAR)
    assert all(eksik.durum(part_id) == "UNKNOWN" for part_id in PARCALAR)


def test_inspect_ve_access_kenar_uretmez():
    recete = yukle()
    hazir = durum(shaft_1="FULL", bearing_1="FULL", cover_1="MISSING")
    adlar = {kenar.action for kenar in gecerli_kenarlar(recete, hazir)}
    assert "INSPECT" not in adlar
    assert "ACCESS" not in adlar
    bozuk = copy.deepcopy(recete)
    for islem in bozuk["operations"]:
        if islem["action"] == "INSPECT":
            islem["transition"] = {"from_state": "UNKNOWN", "to_state": "FULL"}
            islem["part_id"] = "bearing_1"
    bilinmeyen = durum(bearing_1="UNKNOWN")
    assert all(kenar.action != "INSPECT" for kenar in gecerli_kenarlar(bozuk, bilinmeyen))
    assert bilinmeyen.durum("bearing_1") == "UNKNOWN"


def test_erisim_engeli_ve_sokme():
    recete = yukle()
    acik = durum(washer_1="FULL", cover_1="MISSING")
    kapali = durum(washer_1="FULL", cover_1="FULL")
    assert bolge_acik(recete, acik, "circlip_seat")
    assert not bolge_acik(recete, kapali, "circlip_seat")
    assert not bolge_acik(recete, durum(cover_1="UNKNOWN"), "circlip_seat")
    assert any(kenar.action == "REMOVE" and kenar.part_id == "washer_1" for kenar in gecerli_kenarlar(recete, acik))
    assert not any(kenar.action == "REMOVE" for kenar in gecerli_kenarlar(recete, kapali))


def test_gecersiz_kapatma_kenari_yok():
    recete = yukle()
    assert not any(kenar.action == "CLOSE" for kenar in gecerli_kenarlar(recete, durum()))
    tam = durum(shaft_1="FULL", bearing_1="FULL", washer_1="FULL", circlip_1="FULL")
    kapatma = [kenar for kenar in gecerli_kenarlar(recete, tam) if kenar.action == "CLOSE"]
    assert len(kapatma) == 1
    assert kapatma[0].part_id == "cover_1"
    assert kapatma[0].to_state == "FULL"


def test_bagimlilik_ve_sira_kenari_keser():
    recete = copy.deepcopy(yukle())
    for islem in recete["operations"]:
        if islem["action"] == "INSTALL" and islem["part_id"] == "washer_1":
            islem["preconditions"] = []
    eksik_rulman = durum(shaft_1="FULL", bearing_1="MISSING")
    assert not any(
        kenar.action == "INSTALL" and kenar.part_id == "washer_1"
        for kenar in gecerli_kenarlar(recete, eksik_rulman)
    )
    recete["dependencies"] = []
    for islem in recete["operations"]:
        if islem["action"] == "INSTALL" and islem["part_id"] == "bearing_1":
            islem["preconditions"] = []
    rulmansiz_mil = durum(shaft_1="MISSING")
    assert not any(
        kenar.action == "INSTALL" and kenar.part_id == "bearing_1"
        for kenar in gecerli_kenarlar(recete, rulmansiz_mil)
    )


def test_tanimsiz_kimlik_kenar_olmaz():
    recete = copy.deepcopy(yukle())
    recete["operations"].append(
        {
            "action": "INSTALL",
            "part_id": "yok_1",
            "region_id": "shaft_seat",
            "preconditions": [],
            "transition": {"from_state": "MISSING", "to_state": "FULL"},
            "status": "REPRESENTATIVE",
        }
    )
    assert all(kenar.part_id != "yok_1" for kenar in gecerli_kenarlar(recete, durum()))


def test_sokup_takma_ayni_duruma_doner():
    recete = yukle()
    baslangic = durum(shaft_1="FULL", bearing_1="FULL", washer_1="FULL")
    sokme = next(
        kenar
        for kenar in gecerli_kenarlar(recete, baslangic)
        if kenar.action == "REMOVE" and kenar.part_id == "washer_1"
    )
    ara = uygula(baslangic, sokme)
    takma = next(
        kenar
        for kenar in gecerli_kenarlar(recete, ara)
        if kenar.action == "INSTALL" and kenar.part_id == "washer_1"
    )
    assert uygula(ara, takma) == baslangic
    assert baslangic in {baslangic, ara}


def test_kenarlar_deterministik_sirada():
    recete = yukle()
    baslangic = durum(washer_1="FULL")
    sira = [kenar.sira() for kenar in gecerli_kenarlar(recete, baslangic)]
    assert sira == sorted(sira)
    assert ("INSTALL", "shaft_1", "shaft_seat") in sira
    assert ("REMOVE", "washer_1", "washer_seat") in sira


def test_bagli_parca_takiliyken_sokulmez():
    from recovery.state import AssemblyState
    from recovery.state_graph import gecerli_kenarlar

    recete = json.loads((KOK / "tests" / "fixtures" / "assembly_recipe_test.json").read_text(encoding="utf-8"))
    durum = AssemblyState.olustur(
        {
            "shaft_1": "FULL",
            "bearing_1": "FULL",
            "washer_1": "FULL",
            "circlip_1": "FULL",
            "cover_1": "MISSING",
        }
    )
    kenarlar = [(kenar.action, kenar.part_id) for kenar in gecerli_kenarlar(recete, durum)]
    assert ("REMOVE", "washer_1") not in kenarlar
    assert ("REMOVE", "circlip_1") in kenarlar


def main():
    test_durum_degismez_ve_ayni_anahtar()
    test_gorunurluk_montajdan_ayri()
    test_unknown_varsayilmaz()
    test_inspect_ve_access_kenar_uretmez()
    test_erisim_engeli_ve_sokme()
    test_gecersiz_kapatma_kenari_yok()
    test_bagimlilik_ve_sira_kenari_keser()
    test_tanimsiz_kimlik_kenar_olmaz()
    test_sokup_takma_ayni_duruma_doner()
    test_kenarlar_deterministik_sirada()
    test_bagli_parca_takiliyken_sokulmez()
    print("durum grafigi testleri gecti")


if __name__ == "__main__":
    main()
