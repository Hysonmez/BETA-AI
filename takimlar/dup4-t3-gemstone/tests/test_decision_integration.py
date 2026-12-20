"""Observation, karar yardımcıları, MCRA, Recovery ve Verify zinciri.

Sentetik reçete fiziksel ölçüm değildir ve üretim reçetesi değildir.
Sonuç yarışma metriği değildir.

    py -3 tests/test_decision_integration.py
"""

import copy
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from app import KararBaglanti
from core.init import UygulamaHatasi
from decision.dama import hafiza_ac
from recovery.mcra import uretim_kapisi_acik
from recovery.recover import kurtar
from recovery.verify import dogrula_plani


PARCALAR = (
    ("shaft_1", 0, "shaft", "shaft_seat"),
    ("bearing_1", 1, "bearing", "bearing_seat"),
    ("washer_1", 2, "washer", "washer_seat"),
    ("circlip_1", 3, "circlip", "circlip_seat"),
    ("cover_1", 4, "cover", "cover_seat"),
)


def _oku(yol):
    return json.loads(Path(yol).read_text(encoding="utf-8"))


def _sentetik():
    """Temsilî fikstürün bellek kopyası. Diske ve üretim dosyasına yazılmaz."""
    recete = copy.deepcopy(_oku(KOK / "tests" / "fixtures" / "assembly_recipe_mock.json"))
    recete["recipe_id"] = "sentetik-entegrasyon"
    recete["role"] = "representative"
    recete["production_plan_allowed"] = False
    recete["description"] = (
        "Sentetik entegrasyon reçetesi. Fiziksel ölçüm değildir. Üretim reçetesi değildir."
    )
    return recete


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


def _kutu(kayit, bosluk=None):
    return _parca(*kayit, "VISIBLE", [10, 10, 20, 20], 0.9, bosluk)


def _bos_kutu(kayit):
    return _parca(*kayit, "VISIBLE", None, None, None)


def _ortu(kayit, gorunurluk):
    return _parca(*kayit, gorunurluk, None, None, None)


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


def _hepsi(kurucu=None, bosluk=None):
    parcalar = []
    for kayit in PARCALAR:
        if kurucu is not None and kurucu[0] == kayit[0]:
            parcalar.append(kurucu[1](kayit))
            continue
        parcalar.append(_kutu(kayit, bosluk if kayit[0] == "bearing_1" else None))
    return parcalar


def _zincir(recete, gozlem, hafiza=None, ortam="test"):
    bag = KararBaglanti(recete, hafiza)
    karar = bag.karar(gozlem)
    kurtarma = kurtar(recete, karar, ortam=ortam)
    dogrulama = dogrula_plani(recete, kurtarma.mesaj, [gozlem], karar, ortam=ortam)
    return bag, karar, kurtarma, dogrulama


def _yok(karar, kod):
    assert kod not in karar["error_codes"]
    assert all(bulgu["error_code"] != kod for bulgu in karar["findings"])
    assert all(parca["assembly_state"] == "UNKNOWN" for parca in karar["parts"])


def test_kapilar_kapali():
    sentetik = _sentetik()
    uretim = _oku(KOK / "configs" / "assembly_recipe.json")
    assert sentetik["role"] == "representative"
    assert sentetik["production_plan_allowed"] is False
    assert sentetik["verification"]["status"] == "UNVERIFIED"
    assert sentetik["geometry_requirements"][0]["status"] == "UNMEASURED"
    assert sentetik["geometry_requirements"][0]["tolerance_mm"] is None
    assert uretim_kapisi_acik(sentetik) is False
    assert uretim_kapisi_acik(uretim) is False
    assert KararBaglanti().hazir() is False


def test_dogru_montaj_ve_uretim_kapisi():
    recete = _sentetik()
    _bag, karar, kurtarma, dogrulama = _zincir(recete, _gozlem("D1", 10, _hepsi()))
    assert karar["error_codes"] == []
    assert karar["findings"] == []
    assert karar["risk"] == "UNVERIFIED"
    assert all(parca["visibility"] == "VISIBLE" for parca in karar["parts"])
    assert all(parca["assembly_state"] == "UNKNOWN" for parca in karar["parts"])
    assert kurtarma.mesaj is None
    assert kurtarma.neden == "belirsiz"
    assert dogrulama.neden == "plan_yok"
    uretim = kurtar(recete, karar, ortam="production")
    assert uretim.mesaj is None
    assert uretim.neden == "uretim_kapisi"
    assert uretim.arama_durumu == "CALISMADI"


def test_e01_bos_kutu_kod_yazmaz():
    recete = _sentetik()
    parcalar = _hepsi(("washer_1", _bos_kutu))
    _bag, karar, kurtarma, dogrulama = _zincir(recete, _gozlem("E01", 10, parcalar))
    _yok(karar, "E01")
    assert karar["risk"] == "UNVERIFIED"
    assert kurtarma.mesaj is None
    assert dogrulama.mesaj is None


def test_e02_olculmemis_ve_bellek_kapisi():
    recete = _sentetik()
    parcalar = _hepsi(bosluk=1.8)
    _bag, karar, kurtarma, _dogrulama = _zincir(recete, _gozlem("E02a", 10, parcalar))
    _yok(karar, "E02")
    assert kurtarma.neden == "belirsiz"
    bellek = copy.deepcopy(recete)
    bellek["verification"]["status"] = "VERIFIED"
    bellek["verification"]["tolerances_measured"] = True
    bellek["production_plan_allowed"] = False
    olcu = bellek["geometry_requirements"][0]
    olcu["status"] = "MEASURED"
    olcu["tolerance_mm"] = 0.5
    olcu["comparator"] = "lte"
    _bag, karar, kurtarma, dogrulama = _zincir(bellek, _gozlem("E02b", 10, parcalar))
    assert karar["error_codes"] == ["E02"]
    assert karar["findings"][0]["rule_id"] == "gap.bearing_1"
    assert karar["risk"] == "FAULTY"
    assert karar["parts"][1]["assembly_state"] == "UNKNOWN"
    assert kurtarma.mesaj is None
    assert kurtarma.neden == "unknown_hedef"
    assert dogrulama.neden == "plan_yok"
    assert uretim_kapisi_acik(bellek) is False


def test_e03_ve_e01_birlikte_kod_yazmaz():
    recete = _sentetik()
    parcalar = []
    for kayit in PARCALAR:
        if kayit[0] == "bearing_1":
            parcalar.append(_bos_kutu(kayit))
        elif kayit[0] == "washer_1":
            parcalar.append(_kutu(kayit))
        else:
            parcalar.append(_kutu(kayit))
    _bag, karar, kurtarma, _dogrulama = _zincir(recete, _gozlem("E03", 10, parcalar))
    _yok(karar, "E01")
    _yok(karar, "E03")
    assert kurtarma.neden == "belirsiz"


def test_e04_hedef_yok():
    recete = _sentetik()
    parcalar = _hepsi(("shaft_1", _bos_kutu))
    _bag, karar, kurtarma, dogrulama = _zincir(
        recete, _gozlem("E04", 10, parcalar, "CLOSE")
    )
    _yok(karar, "E04")
    assert karar["blocked_actions"] == []
    assert kurtarma.mesaj is None
    assert (kurtarma.mesaj or {}).get("target_state") in (None, {})
    assert dogrulama.neden == "plan_yok"


def test_ortulu_ve_bilinmeyen():
    recete = _sentetik()
    ortulu = _hepsi(("washer_1", lambda kayit: _ortu(kayit, "OCCLUDED")))
    bilinmeyen = _hepsi(("washer_1", lambda kayit: _ortu(kayit, "UNKNOWN")))
    _bag, karar, _kurtarma, _dogrulama = _zincir(recete, _gozlem("O1", 10, ortulu))
    assert karar["parts"][2]["visibility"] == "OCCLUDED"
    assert karar["parts"][2]["assembly_state"] == "UNKNOWN"
    assert karar["error_codes"] == []
    _bag, karar, _kurtarma, _dogrulama = _zincir(recete, _gozlem("O2", 10, bilinmeyen))
    assert karar["parts"][2]["visibility"] == "UNKNOWN"
    assert karar["parts"][2]["assembly_state"] == "UNKNOWN"
    assert karar["risk"] == "UNVERIFIED"


def test_basarisiz_ve_basarili_plan_yok():
    recete = _sentetik()
    gozlem = _gozlem("P1", 10, _hepsi())
    _bag, karar, hatali, _dogrulama = _zincir(recete, gozlem, ortam="production")
    assert hatali.arama_durumu == "CALISMADI"
    assert hatali.mesaj is None
    _bag, _karar, basarili, dogrulama = _zincir(recete, gozlem, ortam="test")
    assert basarili.mesaj is None
    assert basarili.neden == "belirsiz"
    assert (basarili.mesaj or {}).get("ordered_actions", []) == []
    assert dogrulama.neden == "plan_yok"
    assert dogrulama.gercek_basari is False


def test_yeniden_gozlem_plan_yok():
    recete = _sentetik()
    hafiza = hafiza_ac("oturum_a")
    bag = KararBaglanti(recete, hafiza)
    ilk = bag.karar(_gozlem("R1", 10, _hepsi()))
    ikinci = bag.karar(_gozlem("R2", 20, _hepsi(), "RECHECK"))
    kurtarma = kurtar(recete, ilk, ortam="test")
    dogrulama = dogrula_plani(
        recete,
        kurtarma.mesaj,
        [_gozlem("R1", 10, _hepsi()), _gozlem("R2", 20, _hepsi(), "RECHECK")],
        ikinci,
        ortam="test",
    )
    assert ikinci["decision_point_id"] == "R2"
    assert kurtarma.mesaj is None
    assert dogrulama.neden == "plan_yok"
    assert hafiza["processed"] == ["R1", "R2"]


def test_kapanis_ve_tekrar():
    recete = _sentetik()
    hafiza = hafiza_ac("oturum_a")
    kopya = copy.deepcopy(hafiza)
    bag = KararBaglanti(recete, hafiza)
    assert bag.hazir() is True
    assert hafiza == kopya
    parcalar = _hepsi()
    ilk = bag.karar(_gozlem("K1", 10, parcalar))
    tekrar = bag.karar(_gozlem("K1", 10, parcalar))
    assert ilk == tekrar
    assert hafiza["processed"] == ["K1"]
    try:
        bag.karar(_gozlem("K1", 20, _hepsi(("washer_1", _bos_kutu))))
    except UygulamaHatasi as exc:
        assert exc.kod == "karar_noktasi_tekrar"
    else:
        raise AssertionError("tekrar kabul edildi")
    assert hafiza["processed"] == ["K1"]
    bag.karar(_gozlem("K2", 30, parcalar, "CLOSE"))
    assert hafiza["session_status"] == "CLOSED"
    try:
        bag.karar(_gozlem("K3", 40, parcalar, "RECHECK"))
    except UygulamaHatasi as exc:
        assert exc.kod == "oturum_kapali"
    else:
        raise AssertionError("kapali oturum kabul edildi")


def main():
    test_kapilar_kapali()
    test_dogru_montaj_ve_uretim_kapisi()
    test_e01_bos_kutu_kod_yazmaz()
    test_e02_olculmemis_ve_bellek_kapisi()
    test_e03_ve_e01_birlikte_kod_yazmaz()
    test_e04_hedef_yok()
    test_ortulu_ve_bilinmeyen()
    test_basarisiz_ve_basarili_plan_yok()
    test_yeniden_gozlem_plan_yok()
    test_kapanis_ve_tekrar()
    print("karar entegrasyon testleri gecti")


if __name__ == "__main__":
    main()
