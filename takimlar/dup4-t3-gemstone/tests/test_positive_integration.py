"""Pozitif kurtarma zinciri. Sentetiktir, yarışma metriği değildir.

Decision girdisi, Observation çıktısından ayrıdır. Üretim kapısı açılmaz.

    py -3 tests/test_positive_integration.py
"""

import copy
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from app import KararBaglanti
from recovery.mcra import uretim_kapisi_acik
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


def _oku(yol):
    return json.loads(Path(yol).read_text(encoding="utf-8"))


def temsil():
    recete = _oku(KOK / "tests" / "fixtures" / "assembly_recipe_mock.json")
    recete["recipe_id"] = "sentetik-pozitif"
    recete["description"] = (
        "Sentetik test reçetesi. Fiziksel ölçüm değildir. Üretim reçetesi değildir."
    )
    return recete


def gercek():
    return _oku(KOK / "configs" / "assembly_recipe.json")


def ornek_karar():
    return _oku(KOK / "examples" / "decision.json")


def karar_girdisi(durumlar, bulgular, nokta="T04", zaman=4000):
    """Şema geçerli Decision test girdisi. Karar motorunun çıktısı değildir."""
    kayit = copy.deepcopy(ornek_karar())
    for parca in kayit["parts"]:
        parca["assembly_state"] = durumlar[parca["part_id"]]
        parca["visibility"] = "VISIBLE"
    kayit["error_codes"] = [bulgu["error_code"] for bulgu in bulgular]
    kayit["findings"] = bulgular
    kayit["risk"] = "FAULTY" if bulgular else "VALID"
    kayit["blocked_actions"] = []
    kayit["decision_point_id"] = nokta
    kayit["frame_id"] = "frame_{0}".format(nokta)
    kayit["timestamp_ms"] = zaman
    kayit["experiment"] = "D"
    return kayit


def bulgu(kod, parca, kural):
    return {
        "error_code": kod,
        "part_id": parca,
        "rule_id": kural,
        "explanation": "Sentetik test bulgusu. Fiziksel ölçüm değildir.",
    }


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


def gozlem(olay, nokta, zaman, gap=None):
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
                "evidence_id": "ev_{0}_{1}".format(nokta, part_id),
            }
        )
    return {
        "schema_version": "1.3.0",
        "session_id": "session_001",
        "decision_point_id": nokta,
        "frame_id": "frame_{0}".format(nokta),
        "timestamp_ms": zaman,
        "source": "representative",
        "event_type": olay,
        "image": {"width": 320, "height": 320},
        "parts": parcalar,
    }


def adimlar(mesaj):
    return [(adim["action"], adim["part_id"]) for adim in mesaj["ordered_actions"]]


def test_kapilar_kapali():
    recete = temsil()
    assert recete["role"] == "representative"
    assert recete["production_plan_allowed"] is False
    assert uretim_kapisi_acik(recete) is False
    assert uretim_kapisi_acik(gercek()) is False
    assert KararBaglanti().hazir() is False


def test_karar_e01_plan():
    karar = karar_girdisi(taban(), [bulgu("E01", "washer_1", "presence.washer_1")])
    kurtarma = kurtar(temsil(), karar, ortam="test", plan_id="plan_e01")
    assert kurtarma.mesaj["status"] == "PLAN_FOUND"
    assert kurtarma.mesaj["cost_model"] == "UNIFORM_BFS"
    assert adimlar(kurtarma.mesaj) == [
        ("REMOVE", "circlip_1"),
        ("INSTALL", "washer_1"),
        ("INSTALL", "circlip_1"),
    ]
    assert kurtarma.mesaj["operation_count"] == 3
    assert kurtarma.mesaj["target_state"]["washer_1"] == "FULL"
    assert kurtarma.mesaj["addressed_error_codes"] == ["E01"]
    assert kurtarma.montaj_dogrulandi is False
    kapali = kurtar(gercek(), karar, ortam="production", plan_id="plan_e01")
    assert kapali.mesaj is None
    assert kapali.neden == "uretim_kapisi"
    assert kapali.arama_durumu == "CALISMADI"


def test_karar_e02_plan_dogrulanamaz():
    karar = karar_girdisi(
        taban(bearing_1="PARTIAL", washer_1="FULL"),
        [bulgu("E02", "bearing_1", "gap.bearing_1")],
    )
    kurtarma = kurtar(temsil(), karar, ortam="test", plan_id="plan_e02")
    assert kurtarma.mesaj["status"] == "PLAN_FOUND"
    assert adimlar(kurtarma.mesaj) == [("ADJUST", "bearing_1")]
    assert kurtarma.mesaj["operation_count"] == 1
    assert kurtarma.mesaj["target_state"]["bearing_1"] == "FULL"
    assert kurtarma.mesaj["cost_model"] == "UNIFORM_BFS"
    sonuc = dogrula_plani(
        temsil(),
        kurtarma.mesaj,
        [gozlem("OBSERVE", "T04", 4000, gap=1.8), gozlem("RECHECK", "T05", 8000, gap=0.2)],
        karar_girdisi(taban(bearing_1="FULL", washer_1="FULL"), [], nokta="T05", zaman=9000),
        ortam="test",
    )
    assert sonuc.mesaj["result"] == "UNVERIFIED"
    assert sonuc.neden == "tolerans_dogrulanmadi"
    assert sonuc.gercek_basari is False
    assert sonuc.metrik_degil is True


def test_karar_e03_plan():
    karar = karar_girdisi(
        taban(bearing_1="MISSING", washer_1="FULL", circlip_1="MISSING"),
        [bulgu("E03", "washer_1", "sequence.washer_1")],
    )
    kurtarma = kurtar(temsil(), karar, ortam="test", plan_id="plan_e03")
    assert kurtarma.mesaj["status"] == "PLAN_FOUND"
    assert adimlar(kurtarma.mesaj) == [
        ("REMOVE", "washer_1"),
        ("INSTALL", "bearing_1"),
        ("INSTALL", "washer_1"),
    ]
    assert kurtarma.mesaj["operation_count"] == 3
    assert kurtarma.mesaj["target_state"]["bearing_1"] == "FULL"
    assert kurtarma.mesaj["target_state"]["washer_1"] == "FULL"
    assert "E04" not in kurtarma.mesaj["addressed_error_codes"]


def test_karar_e04_hedef_yok():
    karar = karar_girdisi(
        taban(washer_1="FULL", circlip_1="MISSING", cover_1="FULL"),
        [bulgu("E04", "cover_1", "close.cover_1")],
    )
    kurtarma = kurtar(temsil(), karar, ortam="test", plan_id="plan_e04")
    assert kurtarma.mesaj is None
    assert kurtarma.neden == "e04_kanit_yok"
    assert kurtarma.arama_durumu == "NO_VALID_PLAN"


def test_karar_e01_e03_birlikte():
    karar = karar_girdisi(
        taban(bearing_1="MISSING", washer_1="FULL", circlip_1="MISSING"),
        [
            bulgu("E01", "bearing_1", "presence.bearing_1"),
            bulgu("E03", "washer_1", "sequence.washer_1"),
        ],
    )
    kurtarma = kurtar(temsil(), karar, ortam="test", plan_id="plan_e01_e03")
    assert kurtarma.mesaj["status"] == "PLAN_FOUND"
    assert adimlar(kurtarma.mesaj) == [
        ("REMOVE", "washer_1"),
        ("INSTALL", "bearing_1"),
        ("INSTALL", "washer_1"),
    ]
    assert kurtarma.mesaj["addressed_error_codes"] == ["E01", "E03"]
    assert kurtarma.mesaj["operation_count"] == 3


def test_karar_basarili_ve_yeniden_dogrulama():
    ilk = karar_girdisi(taban(), [bulgu("E01", "washer_1", "presence.washer_1")])
    plan = kurtar(temsil(), ilk, ortam="test", plan_id="plan_e01").mesaj
    gozlemler = [gozlem("OBSERVE", "T04", 4000), gozlem("INSTALL", "T05", 8000)]
    duzelmis = karar_girdisi(taban(washer_1="FULL"), [], nokta="T05", zaman=9000)
    sonuc = dogrula_plani(temsil(), plan, gozlemler, duzelmis, ortam="test")
    assert sonuc.mesaj["result"] == "SUCCESS"
    assert sonuc.mesaj["unresolved_errors"] == []
    assert sonuc.gercek_basari is False
    assert sonuc.temsil is True
    tekrar = dogrula_plani(
        temsil(),
        plan,
        gozlemler + [gozlem("RECHECK", "T06", 10000)],
        karar_girdisi(taban(washer_1="FULL"), [], nokta="T06", zaman=11000),
        ortam="test",
    )
    assert tekrar.mesaj["result"] == "SUCCESS"
    assert tekrar.gercek_basari is False
    bag = KararBaglanti(temsil())
    assert bag.hazir() is True
    motor_karari = bag.karar(gozlem("INSTALL", "T05", 8000))
    assert all(parca["assembly_state"] == "UNKNOWN" for parca in motor_karari["parts"])
    assert motor_karari["error_codes"] == []
    motor_sonuc = dogrula_plani(temsil(), plan, gozlemler, motor_karari, ortam="test")
    assert motor_sonuc.mesaj["result"] == "UNVERIFIED"
    assert motor_sonuc.neden == "unknown"
    assert motor_sonuc.gercek_basari is False


def test_karar_basarisiz_ve_eksik():
    ilk = karar_girdisi(taban(), [bulgu("E01", "washer_1", "presence.washer_1")])
    plan = kurtar(temsil(), ilk, ortam="test", plan_id="plan_e01").mesaj
    basarisiz = dogrula_plani(
        temsil(),
        plan,
        [gozlem("OBSERVE", "T04", 4000), gozlem("RECHECK", "T05", 8000)],
        karar_girdisi(taban(), [bulgu("E01", "washer_1", "presence.washer_1")], nokta="T05", zaman=9000),
        ortam="test",
    )
    assert basarisiz.mesaj["result"] == "FAILED"
    assert basarisiz.mesaj["unresolved_errors"] == ["E01"]
    assert basarisiz.hata_suruyor is True
    sira = karar_girdisi(
        taban(bearing_1="MISSING", washer_1="FULL", circlip_1="MISSING"),
        [bulgu("E03", "washer_1", "sequence.washer_1")],
    )
    sira_plani = kurtar(temsil(), sira, ortam="test", plan_id="plan_e03").mesaj
    eksik = dogrula_plani(
        temsil(),
        sira_plani,
        [gozlem("OBSERVE", "T04", 4000), gozlem("RECHECK", "T05", 8000)],
        karar_girdisi(
            taban(washer_1="FULL", circlip_1="MISSING"),
            [],
            nokta="T05",
            zaman=9000,
        ),
        ortam="test",
    )
    assert eksik.mesaj["result"] == "UNVERIFIED"
    assert eksik.neden == "sira_kaniti_yok"
    assert eksik.gercek_basari is False


def test_karar_e03_olay_sirasi_sonrasi():
    karar = karar_girdisi(
        taban(bearing_1="MISSING", washer_1="FULL", circlip_1="MISSING"),
        [bulgu("E03", "washer_1", "sequence.washer_1")],
    )
    plan = kurtar(temsil(), karar, ortam="test", plan_id="plan_e03").mesaj
    gozlemler = [
        gozlem("OBSERVE", "T04", 4000),
        gozlem("REMOVE", "T05", 5000),
        gozlem("INSTALL", "T06", 6000),
        gozlem("INSTALL", "T07", 7000),
        gozlem("RECHECK", "T08", 7500),
    ]
    sonuc = dogrula_plani(
        temsil(),
        plan,
        gozlemler,
        karar_girdisi(
            taban(bearing_1="FULL", washer_1="FULL", circlip_1="MISSING"),
            [],
            nokta="T08",
            zaman=8000,
        ),
        ortam="test",
    )
    assert sonuc.mesaj["result"] == "SUCCESS"
    assert sonuc.mesaj["unresolved_errors"] == []
    assert sonuc.gercek_basari is False


def test_gozlem_hata_kodu_yok():
    recete = temsil()
    bag = KararBaglanti(recete)
    gozlemler = {
        "e01": gozlem("OBSERVE", "G01", 1000),
        "e02": gozlem("OBSERVE", "G02", 2000, gap=1.8),
        "e04": gozlem("CLOSE", "G04", 4000),
    }
    gozlemler["e01"]["parts"][2]["bbox"] = None
    gozlemler["e01"]["parts"][2]["confidence"] = None
    for ad, kayit in gozlemler.items():
        karar = bag.karar(kayit) if ad == "e01" else KararBaglanti(recete).karar(kayit)
        assert karar["error_codes"] == []
        assert all(parca["assembly_state"] == "UNKNOWN" for parca in karar["parts"])
        kurtarma = kurtar(recete, karar, ortam="test", plan_id="plan_{0}".format(ad))
        assert kurtarma.mesaj is None
        assert kurtarma.arama_durumu in ("CALISMADI", "NO_VALID_PLAN")
        assert kurtarma.neden in ("belirsiz", "unknown_hedef", "e04_kanit_yok")


def main():
    test_kapilar_kapali()
    test_karar_e01_plan()
    test_karar_e02_plan_dogrulanamaz()
    test_karar_e03_plan()
    test_karar_e04_hedef_yok()
    test_karar_e01_e03_birlikte()
    test_karar_basarili_ve_yeniden_dogrulama()
    test_karar_basarisiz_ve_eksik()
    test_karar_e03_olay_sirasi_sonrasi()
    test_gozlem_hata_kodu_yok()
    print("pozitif entegrasyon testleri gecti")


if __name__ == "__main__":
    main()
