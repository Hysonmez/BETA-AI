"""Montaj kanıtı prototipi. Sentetiktir, yarışma metriği değildir.

Decision kayıtları elle yazılmaz. Üretim kapısı değişmez.

    py -3 tests/test_assembly_evidence.py
"""

import copy
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "tests"))

from app import KararBaglanti
from assembly_evidence import KanitHatasi, durum_cikar, kanit_olustur, kanitlari_kullan
from decision.tespit import parca_kaniti
from recovery.mcra import uretim_kapisi_acik
from recovery.recover import kurtar
from recovery.verify import dogrula_plani


OTURUM = "session_001"
KARE = "frame_004"
SONRAKI = "frame_006"
BOLGE = "washer_seat"
PARCALAR = (
    ("shaft_1", 0, "shaft", "shaft_seat"),
    ("bearing_1", 1, "bearing", "bearing_seat"),
    ("washer_1", 2, "washer", "washer_seat"),
    ("circlip_1", 3, "circlip", "circlip_seat"),
    ("cover_1", 4, "cover", "cover_seat"),
)


def _recete():
    recete = json.loads((KOK / "tests" / "fixtures" / "assembly_recipe_mock.json").read_text(encoding="utf-8"))
    recete["recipe_id"] = "sentetik-kanit"
    recete["description"] = "Sentetik kanıt denemesi. Fiziksel ölçüm ve yarışma metriği değildir."
    return recete


def _pul(gorunurluk="VISIBLE", kutu=None, guven=None, kanit="ev_washer_1", bolge=BOLGE):
    return {
        "part_id": "washer_1",
        "region_id": bolge,
        "class_id": 2,
        "class_name": "washer",
        "bbox": kutu,
        "confidence": guven,
        "visibility": gorunurluk,
        "gap_mm": None,
        "evidence_id": kanit,
    }


def _bos_pul():
    return kanit_olustur(OTURUM, KARE, "washer_1", BOLGE, "ev_washer_1", "EMPTY")


def _durum(parca, kanitlar, kare=KARE, bolge=BOLGE, oturum=OTURUM):
    return durum_cikar(parca, kanitlar, oturum, kare, bolge)


def test_bos_bolge_missing_olur():
    durum = _durum(_pul(), [_bos_pul()])
    assert durum == "MISSING"


def test_doluluk_ve_kutu_full_degildir():
    dolu = kanit_olustur(OTURUM, KARE, "washer_1", BOLGE, "ev_washer_1", "OCCUPIED")
    assert _durum(_pul(kutu=[10, 10, 20, 20], guven=0.95), [dolu]) == "UNKNOWN"
    assert _durum(_pul(kutu=[10, 10, 20, 20], guven=0.95), []) == "UNKNOWN"
    assert parca_kaniti(_pul(kutu=[10, 10, 20, 20], guven=0.95))["assembly_state"] == "UNKNOWN"


def test_full_ve_partial_ayri_kanit_ister():
    kismi = kanit_olustur(
        OTURUM, KARE, "washer_1", BOLGE, "ev_washer_1", "OCCUPIED", assembly_verification="PARTIAL"
    )
    assert _durum(_pul(), [kismi]) == "PARTIAL"
    tam = kanit_olustur(
        OTURUM,
        KARE,
        "washer_1",
        BOLGE,
        "ev_washer_1",
        "OCCUPIED",
        measurement_status="CALIBRATED",
        assembly_verification="VERIFIED",
        geometric_fit="FIT",
    )
    assert _durum(_pul(), [tam]) == "FULL"
    kalibrasyonsuz = kanit_olustur(
        OTURUM,
        KARE,
        "washer_1",
        BOLGE,
        "ev_washer_1",
        "OCCUPIED",
        measurement_status="UNCALIBRATED",
    )
    assert _durum(_pul(), [kalibrasyonsuz]) == "UNKNOWN"


def test_negatif_kanitlar():
    bos = _bos_pul()
    assert _durum(_pul(gorunurluk="OCCLUDED"), [bos]) == "UNKNOWN"
    assert _durum(_pul(), []) == "UNKNOWN"
    assert _durum(_pul(kutu=[10, 10, 20, 20], guven=0.1), []) == "UNKNOWN"
    guvensiz = kanit_olustur(
        OTURUM,
        KARE,
        "washer_1",
        BOLGE,
        "ev_washer_1",
        "EMPTY",
        detection_reliability="UNRELIABLE",
    )
    assert _durum(_pul(guven=0.1), [guvensiz]) == "UNKNOWN"
    yanlis_bolge = kanit_olustur(OTURUM, KARE, "washer_1", "cover_seat", "ev_washer_1", "EMPTY")
    assert _durum(_pul(), [yanlis_bolge]) == "UNKNOWN"
    assert _durum(_pul(), [bos], oturum="baska_oturum") == "UNKNOWN"
    assert _durum(_pul(), [bos], kare=SONRAKI) == "UNKNOWN"
    celiski = kanit_olustur(OTURUM, KARE, "washer_1", BOLGE, "ev_washer_1", "OCCUPIED")
    assert _durum(_pul(), [bos, celiski]) == "UNKNOWN"
    dogrulanmamis = kanit_olustur(
        OTURUM, KARE, "washer_1", BOLGE, "ev_washer_1", "OCCUPIED", assembly_verification="UNVERIFIED"
    )
    assert _durum(_pul(kutu=[10, 10, 20, 20], guven=0.9), [dogrulanmamis]) == "UNKNOWN"
    assert _durum(_pul(), [bos, copy.deepcopy(bos)]) == "MISSING"
    try:
        kanit_olustur(OTURUM, KARE, "washer_1", BOLGE, "", "EMPTY")
    except KanitHatasi as exc:
        assert exc.kod == "evidence_id_yok"
    else:
        raise AssertionError("eksik evidence_id kabul edildi")
    try:
        kanitlari_kullan([bos, kanit_olustur("baska", KARE, "washer_1", BOLGE, "ev_2", "EMPTY")])
    except KanitHatasi as exc:
        assert exc.kod == "kanit_karisti"
    else:
        raise AssertionError("oturumlar birleşti")
    try:
        kanitlari_kullan([bos, kanit_olustur(OTURUM, SONRAKI, "washer_1", BOLGE, "ev_2", "EMPTY")])
    except KanitHatasi as exc:
        assert exc.kod == "kanit_karisti"
    else:
        raise AssertionError("kareler birleşti")


def _gozlem(kare, nokta, zaman, olay):
    parcalar = []
    for kimlik, sinif, ad, bolge in PARCALAR:
        parcalar.append(
            {
                "part_id": kimlik,
                "region_id": bolge,
                "class_id": sinif,
                "class_name": ad,
                "bbox": None if kimlik in ("washer_1", "circlip_1", "cover_1") else [10, 10, 20, 20],
                "confidence": None if kimlik in ("washer_1", "circlip_1", "cover_1") else 0.9,
                "visibility": "UNKNOWN" if kimlik in ("circlip_1", "cover_1") else "VISIBLE",
                "gap_mm": None,
                "evidence_id": "ev_{0}".format(kimlik),
            }
        )
    return {
        "schema_version": "1.3.0",
        "session_id": OTURUM,
        "decision_point_id": nokta,
        "frame_id": kare,
        "timestamp_ms": zaman,
        "source": "representative",
        "event_type": olay,
        "image": {"width": 320, "height": 320},
        "parts": parcalar,
    }


def test_e01_zinciri_karar_yardimcisina_baglanmaz():
    recete = _recete()
    assert recete["production_plan_allowed"] is False
    assert uretim_kapisi_acik(recete) is False
    ilk_kanit = [_bos_pul()]
    ilk = _gozlem(KARE, "T04", 4000, "OBSERVE")
    pul = ilk["parts"][2]
    assert _durum(pul, ilk_kanit) == "MISSING"
    assert all(
        _durum(parca, ilk_kanit, bolge=parca["region_id"]) == "UNKNOWN"
        for parca in ilk["parts"]
        if parca["part_id"] != "washer_1"
    )
    bag = KararBaglanti(recete)
    assert bag.hazir() is True
    karar = bag.karar(ilk)
    assert karar["error_codes"] == []
    assert all(parca["assembly_state"] == "UNKNOWN" for parca in karar["parts"])
    kurtarma = kurtar(recete, karar, ortam="test", plan_id="plan_kanit")
    assert kurtarma.mesaj is None
    assert kurtarma.neden in ("belirsiz", "unknown_hedef")
    sonraki_kanit = [
        kanit_olustur(
            OTURUM,
            SONRAKI,
            "washer_1",
            BOLGE,
            "ev_washer_1",
            "OCCUPIED",
            assembly_verification="VERIFIED",
            geometric_fit="FIT",
        )
    ]
    sonraki = _gozlem(SONRAKI, "T05", 8000, "OBSERVE")
    assert _durum(sonraki["parts"][2], sonraki_kanit, kare=SONRAKI) == "FULL"
    assert _durum(sonraki["parts"][2], ilk_kanit, kare=SONRAKI) == "UNKNOWN"
    ikinci = bag.karar(sonraki)
    assert ikinci["error_codes"] == ["E01"]
    assert ikinci["parts"][2]["assembly_state"] == "MISSING"
    assert ikinci["parts"][0]["assembly_state"] == "FULL"
    assert ikinci["parts"][1]["assembly_state"] == "FULL"
    assert ikinci["parts"][3]["assembly_state"] == "UNKNOWN"
    assert ikinci["parts"][4]["assembly_state"] == "UNKNOWN"
    assert ikinci["risk"] == "FAULTY"
    dogrulama = dogrula_plani(recete, kurtarma.mesaj, [ilk, sonraki], ikinci, ortam="test")
    assert dogrulama.neden == "plan_yok"
    assert dogrulama.gercek_basari is False
    assert recete["production_plan_allowed"] is False


def main():
    test_bos_bolge_missing_olur()
    test_doluluk_ve_kutu_full_degildir()
    test_full_ve_partial_ayri_kanit_ister()
    test_negatif_kanitlar()
    test_e01_zinciri_karar_yardimcisina_baglanmaz()
    print("montaj kaniti prototip testleri gecti")


if __name__ == "__main__":
    main()
