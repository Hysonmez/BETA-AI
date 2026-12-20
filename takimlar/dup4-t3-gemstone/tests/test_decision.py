"""Karar yardımcıları. Sentetik reçete diske yazılmaz.

    py -3 tests/test_decision.py
"""

import copy
import json
import sys
import tempfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from app import KararBaglanti
from core.init import UygulamaHatasi
from decision.adg import dongu_mu, fiziksel_kenarlar
from decision.dama import hafiza_ac, isle
from decision.kural import bulgu_ekle, kural_kimligi
from decision.siniflar import eslesmeleri_oku
from decision.tespit import olcu_uyuyor, risk_belirle


PARCALAR = (
    ("shaft_1", 0, "shaft", "shaft_seat"),
    ("bearing_1", 1, "bearing", "bearing_seat"),
    ("washer_1", 2, "washer", "washer_seat"),
    ("circlip_1", 3, "circlip", "circlip_seat"),
    ("cover_1", 4, "cover", "cover_seat"),
)


def _oku(yol):
    return json.loads(Path(yol).read_text(encoding="utf-8"))


def _parca(kimlik, sinif, ad, bolge, gorunurluk="VISIBLE", kutu=None, guven=None, bosluk=None):
    return {
        "part_id": kimlik,
        "region_id": bolge,
        "class_id": sinif,
        "class_name": ad,
        "bbox": kutu,
        "confidence": guven,
        "visibility": gorunurluk,
        "gap_mm": bosluk,
        "evidence_id": "ev_{0}".format(kimlik),
    }


def _kutu(kimlik, sinif, ad, bolge, bosluk=None):
    return _parca(kimlik, sinif, ad, bolge, "VISIBLE", [10, 10, 20, 20], 0.9, bosluk)


def _bos(kimlik, sinif, ad, bolge):
    return _parca(kimlik, sinif, ad, bolge, "VISIBLE", None, None, None)


def _ortulu(kimlik, sinif, ad, bolge, gorunurluk):
    return _parca(kimlik, sinif, ad, bolge, gorunurluk, None, None, None)


def _gozlem(nokta, zaman, parcalar, olay="OBSERVE", oturum="oturum_a"):
    return {
        "schema_version": "1.3.0",
        "session_id": oturum,
        "decision_point_id": nokta,
        "frame_id": "kare_{0}".format(nokta),
        "timestamp_ms": zaman,
        "source": "representative",
        "event_type": olay,
        "image": {"width": 320, "height": 320},
        "parts": parcalar,
    }


def _uretim():
    return _oku(KOK / "configs" / "assembly_recipe.json")


def _temsil():
    return _oku(KOK / "tests" / "fixtures" / "assembly_recipe_mock.json")


def _sentetik():
    """Bellek içi kapı. Fiziksel doğrulama değildir ve dosyaya yazılmaz."""
    recete = _uretim()
    recete["recipe_id"] = "sentetik-kapi"
    recete["role"] = "representative"
    recete["production_plan_allowed"] = False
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


def _hata(cagri, kod):
    try:
        cagri()
    except UygulamaHatasi as exc:
        assert exc.kod == kod, exc.kod
    else:
        raise AssertionError(kod)


def test_sinif_listesi():
    eslesme = eslesmeleri_oku()
    assert eslesme == {0: "shaft", 1: "bearing", 2: "washer", 3: "circlip", 4: "cover"}
    bozuk = {"classes": [{"class_id": 0, "class_name": "shaft"}, {"class_id": 0, "class_name": "shaft"}]}
    with tempfile.TemporaryDirectory() as klasor:
        yol = Path(klasor) / "class_mapping.json"
        yol.write_text(json.dumps(bozuk), encoding="utf-8")
        _hata(lambda: eslesmeleri_oku(yol), "sinif_uyumsuz")
        yol.write_text(
            json.dumps({"classes": [{"class_id": 9, "class_name": "gear"}]}),
            encoding="utf-8",
        )
        _hata(lambda: eslesmeleri_oku(yol), "sinif_uyumsuz")


def test_kural_kimligi():
    assert kural_kimligi("E01", "washer_1") == "presence.washer_1"
    assert kural_kimligi("E02", "bearing_1") == "gap.bearing_1"
    assert kural_kimligi("E03", "washer_1") == "sequence.washer_1"
    assert kural_kimligi("E04", "cover_1") == "close.cover_1"
    bulgular = []
    bulgu_ekle(bulgular, "E01", "washer_1", "görünür boşluk", ["ev_washer_1"])
    bulgu_ekle(bulgular, "E01", "washer_1", "ikinci", ["ev_washer_1"])
    assert len(bulgular) == 1
    assert bulgular[0]["rule_id"]
    _hata(lambda: kural_kimligi("E01", ""), "kural_kimligi_yok")


def test_olcu_karsilastiricilari():
    assert olcu_uyuyor("lte", 0.4, 0.5) is True
    assert olcu_uyuyor("lte", 0.8, 0.5) is False
    assert olcu_uyuyor("gte", 0.8, 0.5) is True
    assert olcu_uyuyor("gte", 0.2, 0.5) is False
    assert olcu_uyuyor("eq", 0.5, 0.5) is True
    assert olcu_uyuyor("eq", 0.6, 0.5) is False
    assert olcu_uyuyor("band", 0.4, 0.5) is None


def test_risk_kumesi():
    assert risk_belirle([{"error_code": "E02"}], [], True) == "FAULTY"
    assert risk_belirle([], [{"action": "CLOSE", "part_id": "cover_1"}], False) == "RISKY"
    assert risk_belirle([], [], True) == "UNVERIFIED"
    assert risk_belirle([], [], False) == "VALID"


def test_dogru_montaj_valid_olmaz():
    parcalar = [_kutu(*kayit) for kayit in PARCALAR]
    karar = KararBaglanti(_uretim()).karar(_gozlem("T1", 10, parcalar))
    assert karar["error_codes"] == []
    assert karar["findings"] == []
    assert karar["risk"] == "UNVERIFIED"
    assert all(parca["assembly_state"] == "UNKNOWN" for parca in karar["parts"])
    assert all(parca["visibility"] == "VISIBLE" for parca in karar["parts"])
    assert karar["producer"] == "decision_engine"
    assert karar["experiment"] is None


def test_eksik_parca_kaniti():
    recete = _sentetik()
    recete["verification"]["sequence_verified"] = True
    recete["sequence"] = {"status": "VERIFIED", "part_ids": ["washer_1"]}
    bos = [_bos(*kayit) if kayit[0] == "washer_1" else _kutu(*kayit) for kayit in PARCALAR]
    karar = KararBaglanti(recete).karar(_gozlem("T2", 10, bos))
    assert karar["error_codes"] == []
    assert karar["findings"] == []
    assert karar["parts"][2]["assembly_state"] == "UNKNOWN"
    assert karar["risk"] == "UNVERIFIED"
    ortulu = [_ortulu(*kayit, "OCCLUDED") if kayit[0] == "washer_1" else _kutu(*kayit) for kayit in PARCALAR]
    bilinmeyen = [_ortulu(*kayit, "UNKNOWN") if kayit[0] == "washer_1" else _kutu(*kayit) for kayit in PARCALAR]
    assert "E01" not in KararBaglanti(recete).karar(_gozlem("T3", 10, ortulu))["error_codes"]
    assert "E01" not in KararBaglanti(recete).karar(_gozlem("T4", 10, bilinmeyen))["error_codes"]
    assert "E01" not in KararBaglanti(_uretim()).karar(_gozlem("T5", 10, bos))["error_codes"]


def test_tolerans_ihlali_ve_bos_olcu():
    recete = _sentetik()
    recete["verification"]["tolerances_measured"] = True
    recete["geometry_requirements"][0]["status"] = "MEASURED"
    recete["geometry_requirements"][0]["tolerance_mm"] = 0.5
    recete["geometry_requirements"][0]["comparator"] = "lte"
    parcalar = [_kutu(*kayit, 0.8) if kayit[0] == "bearing_1" else _kutu(*kayit) for kayit in PARCALAR]
    karar = KararBaglanti(recete).karar(_gozlem("T6", 10, parcalar))
    assert karar["error_codes"] == ["E02"]
    assert karar["findings"][0]["rule_id"] == "gap.bearing_1"
    assert karar["risk"] == "FAULTY"
    bosluk_yok = [_kutu(*kayit) for kayit in PARCALAR]
    assert "E02" not in KararBaglanti(recete).karar(_gozlem("T7", 10, bosluk_yok))["error_codes"]
    icinde = [_kutu(*kayit, 0.4) if kayit[0] == "bearing_1" else _kutu(*kayit) for kayit in PARCALAR]
    assert "E02" not in KararBaglanti(recete).karar(_gozlem("T8", 10, icinde))["error_codes"]
    olculmemis = [_kutu(*kayit, 1.8) if kayit[0] == "bearing_1" else _kutu(*kayit) for kayit in PARCALAR]
    assert "E02" not in KararBaglanti(_uretim()).karar(_gozlem("T9", 10, olculmemis))["error_codes"]


def test_sira_ihlali_ve_bos_graf():
    recete = _sentetik()
    recete["verification"]["dependencies_verified"] = True
    recete["dependencies"] = [
        {"part_id": "washer_1", "depends_on": ["bearing_1"], "status": "VERIFIED"}
    ]
    parcalar = []
    for kayit in PARCALAR:
        if kayit[0] == "bearing_1":
            parcalar.append(_bos(*kayit))
        elif kayit[0] == "washer_1":
            parcalar.append(_kutu(*kayit))
        else:
            parcalar.append(_kutu(*kayit))
    karar = KararBaglanti(recete).karar(_gozlem("T10", 10, parcalar))
    assert karar["error_codes"] == []
    assert all(parca["assembly_state"] == "UNKNOWN" for parca in karar["parts"])
    belirsiz = []
    for kayit in PARCALAR:
        if kayit[0] == "bearing_1":
            belirsiz.append(_ortulu(*kayit, "UNKNOWN"))
        elif kayit[0] == "washer_1":
            belirsiz.append(_kutu(*kayit))
        else:
            belirsiz.append(_kutu(*kayit))
    assert "E03" not in KararBaglanti(recete).karar(_gozlem("T11", 10, belirsiz))["error_codes"]
    assert fiziksel_kenarlar(_uretim()) == []
    assert "E03" not in KararBaglanti(_temsil()).karar(_gozlem("T12", 10, parcalar))["error_codes"]
    demo = {"required": ["B1", "W1"], "before": {"W1": ["B1"]}}
    assert fiziksel_kenarlar(demo) == []
    assert dongu_mu([("bearing_1", "washer_1"), ("washer_1", "bearing_1")]) is True
    dongu = copy.deepcopy(recete)
    dongu["dependencies"] = [
        {"part_id": "washer_1", "depends_on": ["bearing_1"], "status": "VERIFIED"},
        {"part_id": "bearing_1", "depends_on": ["washer_1"], "status": "VERIFIED"},
    ]
    _hata(lambda: KararBaglanti(dongu).karar(_gozlem("T13", 10, parcalar)), "bagimlilik_dongusu")


def test_kapatma_ihlali_ve_bos_kosul():
    recete = _sentetik()
    recete["verification"]["close_preconditions_verified"] = True
    recete["close_preconditions"] = [
        {
            "action": "CLOSE",
            "part_id": "cover_1",
            "region_id": "cover_seat",
            "required_states": [{"part_id": "shaft_1", "assembly_state": "FULL"}],
            "status": "VERIFIED",
        }
    ]
    bos = [_bos(*kayit) if kayit[0] == "shaft_1" else _kutu(*kayit) for kayit in PARCALAR]
    acik = KararBaglanti(recete).karar(_gozlem("T14", 10, bos, "OBSERVE"))
    assert acik["error_codes"] == []
    assert acik["risk"] == "UNVERIFIED"
    assert acik["blocked_actions"] == []
    kapali = KararBaglanti(recete).karar(_gozlem("T15", 10, bos, "CLOSE"))
    assert kapali["error_codes"] == []
    assert kapali["risk"] == "UNVERIFIED"
    assert "E04" not in KararBaglanti(_uretim()).karar(_gozlem("T16", 10, bos, "CLOSE"))["error_codes"]
    ortulu = [_ortulu(*kayit, "OCCLUDED") if kayit[0] == "shaft_1" else _kutu(*kayit) for kayit in PARCALAR]
    bekleyen = KararBaglanti(recete).karar(_gozlem("T17", 10, ortulu, "CLOSE"))
    assert bekleyen["error_codes"] == []
    assert bekleyen["risk"] == "UNVERIFIED"


def test_dama_oturum_ve_zaman():
    hafiza = hafiza_ac("oturum_a")
    ilk = _gozlem("T20", 10, [_kutu(*kayit) for kayit in PARCALAR], "INSTALL")
    isle(hafiza, ilk)
    isle(hafiza, ilk)
    assert hafiza["processed"] == ["T20"]
    diger = _gozlem("T20", 20, [_bos(*kayit) for kayit in PARCALAR], "OBSERVE")
    _hata(lambda: isle(hafiza, diger), "karar_noktasi_tekrar")
    assert hafiza["processed"] == ["T20"]
    _hata(lambda: isle(hafiza, _gozlem("T21", 10, [_kutu(*kayit) for kayit in PARCALAR])), "zaman_gecersiz")
    _hata(lambda: isle(hafiza_ac("oturum_a"), _gozlem("T22", True, [_kutu(*kayit) for kayit in PARCALAR])), "zaman_gecersiz")
    kapanis = _gozlem("T23", 30, [_kutu(*kayit) for kayit in PARCALAR], "CLOSE")
    isle(hafiza, kapanis)
    _hata(lambda: isle(hafiza, _gozlem("T24", 40, [_kutu(*kayit) for kayit in PARCALAR], "RECHECK")), "oturum_kapali")
    biri = hafiza_ac("oturum_a")
    iki = hafiza_ac("oturum_b")
    isle(biri, _gozlem("T25", 10, [_kutu(*PARCALAR[0])], "INSTALL", "oturum_a"))
    _hata(lambda: isle(iki, _gozlem("T26", 10, [_kutu(*PARCALAR[0])], "OBSERVE", "oturum_a")), "oturum_farkli")
    assert iki["parts"] == {}
    assert "shaft_1" in biri["parts"]


def test_baglanti_semasi_ve_tekrar():
    recete = _uretim()
    bag = KararBaglanti(recete)
    parcalar = [_kutu(*kayit) for kayit in PARCALAR]
    ilk = bag.karar(_gozlem("T30", 10, parcalar))
    ikinci = bag.karar(_gozlem("T30", 10, parcalar))
    assert ilk == ikinci
    assert set(ilk["error_codes"]) == {bulgu["error_code"] for bulgu in ilk["findings"]}
    _hata(lambda: KararBaglanti().karar(ilk), "karar_motoru_yok")
    _hata(
        lambda: bag.karar(_gozlem("T31", 20, parcalar, oturum="oturum_b")),
        "oturum_farkli",
    )


def test_mil_gorunmeyince_onceki_tam_kalir():
    recete = _oku(KOK / "tests" / "fixtures" / "assembly_recipe_test.json")
    bag = KararBaglanti(recete)
    tam = [_kutu(*kayit) for kayit in PARCALAR]
    bag.karar(_gozlem("M1", 1000, tam))
    bag.karar(_gozlem("M2", 2000, tam))
    kayip = [_ortulu(*PARCALAR[0], "UNKNOWN")] + [_kutu(*kayit) for kayit in PARCALAR[1:]]
    karar = bag.karar(_gozlem("M3", 3000, kayip))
    mil = next(parca for parca in karar["parts"] if parca["part_id"] == "shaft_1")
    assert mil["assembly_state"] == "UNKNOWN"
    assert mil["visibility"] == "UNKNOWN"
    from recovery.mcra import plan_girdisi

    plan = plan_girdisi(karar, bag.hafiza)
    mil_plan = next(parca for parca in plan["parts"] if parca["part_id"] == "shaft_1")
    assert mil_plan["assembly_state"] == "FULL"
    assert karar["parts"][0]["assembly_state"] == "UNKNOWN"
    ortu = [_ortulu(*PARCALAR[0], "OCCLUDED")] + [_kutu(*kayit) for kayit in PARCALAR[1:]]
    ortulu_karar = bag.karar(_gozlem("M4", 4000, ortu))
    mil_ortu = next(parca for parca in ortulu_karar["parts"] if parca["part_id"] == "shaft_1")
    assert mil_ortu["assembly_state"] == "UNKNOWN"
    sokulen = KararBaglanti(recete)
    sokulen.karar(_gozlem("S1", 1000, tam))
    sokulen.karar(_gozlem("S2", 2000, tam))
    sonra = sokulen.karar(_gozlem("S3", 3000, kayip, "REMOVE"))
    mil_sonra = next(parca for parca in sonra["parts"] if parca["part_id"] == "shaft_1")
    assert mil_sonra["assembly_state"] == "UNKNOWN"


def main():
    test_sinif_listesi()
    test_kural_kimligi()
    test_olcu_karsilastiricilari()
    test_risk_kumesi()
    test_dogru_montaj_valid_olmaz()
    test_eksik_parca_kaniti()
    test_tolerans_ihlali_ve_bos_olcu()
    test_sira_ihlali_ve_bos_graf()
    test_kapatma_ihlali_ve_bos_kosul()
    test_dama_oturum_ve_zaman()
    test_baglanti_semasi_ve_tekrar()
    test_mil_gorunmeyince_onceki_tam_kalir()
    print("karar yardimci testleri gecti")


if __name__ == "__main__":
    main()
