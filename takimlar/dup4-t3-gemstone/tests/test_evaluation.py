"""Değerlendirme kapıları. Resmî sonuc.json yazılmaz.

    py -3 tests/test_evaluation.py
"""

import json
import sys
import tempfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from evaluation.experiment_runner import deneyleri_karsilastir
from evaluation.init import DegerlendirmeHatasi, degerlendirme_hazirla, resmi_kosullar
from evaluation.metrics import beklenen_oku, hesapla
from evaluation.recovery_metrics import duzeltme_metrikleri
from evaluation.report import sonuc_govdesi, sonuc_yaz
from evaluation.verification_metrics import dogrulama_metrikleri


def _beklenen(kodlar):
    return {
        "role": "evaluation_only",
        "session_id": "oturum_a",
        "decision_points": [
            {"decision_point_id": "T01", "frame_id": "kare_1", "error_codes": kodlar}
        ],
    }


def _tahmin(kodlar, deney, producer):
    return {
        "session_id": "oturum_a",
        "experiment": deney,
        "producer": producer,
        "decision_points": [{"decision_point_id": "T01", "error_codes": kodlar}],
    }


def _hata(cagri, kod):
    try:
        cagri()
    except DegerlendirmeHatasi as exc:
        assert exc.kod == kod
    else:
        raise AssertionError(kod)


def test_deneyler_ayni_noktada():
    beklenen = [_beklenen(["E01", "E02"])]
    tahminler = {
        "A": [_tahmin(["E01"], "A", "yolo")],
        "C": [_tahmin(["E01", "E02"], "C", "decision_engine")],
        "D": [_tahmin(["E01", "E02"], "D", "decision_engine")],
    }
    sonuc = deneyleri_karsilastir(beklenen, tahminler)
    assert sonuc["A"]["micro_f1"] == 2 / 3
    assert sonuc["C"]["micro_f1"] == 1
    assert sonuc["D"]["micro_f1"] == sonuc["C"]["micro_f1"]
    assert sonuc["A"]["karar_noktasi_sayisi"] == sonuc["C"]["karar_noktasi_sayisi"] == sonuc["D"]["karar_noktasi_sayisi"]
    assert set(sonuc["A"]["hata_evreni"]) == {"E01", "E02", "E03", "E04"}
    farkli = [_tahmin(["E01"], "B", "yolo_opencv")]
    farkli[0]["decision_points"].append({"decision_point_id": "T02", "error_codes": []})
    _hata(
        lambda: deneyleri_karsilastir(beklenen, {"A": tahminler["A"], "B": farkli}),
        "karar_noktasi_eslesmedi",
    )


def test_gercek_cevap_sizintisi():
    tahmin = _tahmin(["E01"], "A", "yolo")
    tahmin["expected_error_codes"] = ["E01"]
    _hata(lambda: hesapla([_beklenen(["E01"])], [tahmin], "A"), "gercek_cevap_sizintisi")
    with tempfile.TemporaryDirectory() as klasor:
        yol = Path(klasor) / "expected.json"
        yol.write_text(json.dumps(_beklenen(["E01"])), encoding="utf-8")
        okunan = beklenen_oku(yol)
        assert okunan["role"] == "evaluation_only"
        sizdiran = _tahmin(["E01"], "A", "yolo")
        sizdiran["kaynak"] = str(yol)
        _hata(lambda: hesapla([okunan], [sizdiran], "A"), "gercek_cevap_sizintisi")


def test_arama_siniri_cozum_degildir():
    planlar = [
        {
            "session_id": "oturum_a",
            "decision_point_id": "T01",
            "arama_durumu": "ARAMA_SINIRI",
            "status": None,
        }
    ]
    referanslar = [
        {
            "session_id": "oturum_a",
            "decision_point_id": "T01",
            "reference_plan_valid": False,
        }
    ]
    sonuc = duzeltme_metrikleri(planlar, referanslar, _uretim_recetesi())
    assert sonuc["arama_siniri"] == 1
    assert sonuc["cozum_bulunamadi"] == 0
    assert sonuc["degerlendirilen"] == 1
    assert sonuc["plan_bulunma_orani"] == 0
    assert sonuc["gecerli_plan_orani"] == 0
    assert sonuc["plan_gecerlilik_orani"] is None
    assert sonuc["islem_tasarrufu"] is None
    assert sonuc["f1_disi"] is True
    planlar[0]["status"] = "NO_VALID_PLAN"
    _hata(lambda: duzeltme_metrikleri(planlar, referanslar), "arama_siniri_cozum_degil")


def _uretim_recetesi():
    return json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))


def _kapali_recete():
    """Bellek içi kapı. Diske yazılmaz. Tolerans sayısı ölçülmüş milimetre değildir."""
    recete = json.loads((KOK / "tests" / "fixtures" / "assembly_recipe_mock.json").read_text(encoding="utf-8"))
    recete["role"] = "production"
    recete["production_plan_allowed"] = True
    recete["verification"] = {
        "status": "VERIFIED",
        "sequence_verified": True,
        "dependencies_verified": True,
        "access_verified": True,
        "install_remove_verified": True,
        "tolerances_measured": True,
        "close_preconditions_verified": True,
    }
    recete["sequence"]["status"] = "VERIFIED"
    for alan in ("dependencies", "access_constraints", "operations", "close_preconditions"):
        for kayit in recete[alan]:
            kayit["status"] = "VERIFIED"
    olcu = recete["geometry_requirements"][0]
    olcu["status"] = "MEASURED"
    olcu["tolerance_mm"] = 1
    olcu["comparator"] = "lte"
    return recete


def _uc():
    baslangic = {
        "shaft_1": "FULL",
        "bearing_1": "PARTIAL",
        "washer_1": "FULL",
        "circlip_1": "MISSING",
        "cover_1": "MISSING",
    }
    hedef = dict(baslangic)
    hedef["bearing_1"] = "FULL"
    return baslangic, hedef


def test_plan_found_fiziksel_degildir():
    baslangic, hedef = _uc()
    planlar = [
        {
            "session_id": "oturum_a",
            "decision_point_id": "T01",
            "status": "PLAN_FOUND",
            "operation_count": 1,
            "start_state": baslangic,
            "target_state": hedef,
            "ordered_actions": [
                {"action": "ADJUST", "part_id": "bearing_1", "region_id": "bearing_seat"}
            ],
        }
    ]
    referanslar = [
        {"session_id": "oturum_a", "decision_point_id": "T01", "reference_plan_valid": False}
    ]
    sonuc = duzeltme_metrikleri(planlar, referanslar, _uretim_recetesi())
    assert sonuc["plan_bulundu"] == 1
    assert sonuc["plan_bulunma_orani"] == 1
    assert sonuc["fiziksel_gecerli"] == 0
    assert sonuc["gecerli_plan_orani"] == 0
    assert sonuc["plan_gecerlilik_orani"] == 0
    assert sonuc["recete_dogrulanmadi"] == 1
    assert sonuc["islem_tasarrufu"] is None


def test_islem_tasarrufu_ayni_durum():
    baslangic, hedef = _uc()
    aday = [{"action": "ADJUST", "part_id": "bearing_1", "region_id": "bearing_seat"}]
    referans_adim = aday + [
        {"action": "REMOVE", "part_id": "washer_1", "region_id": "washer_seat"},
        {"action": "INSTALL", "part_id": "washer_1", "region_id": "washer_seat"},
    ]
    planlar = [
        {
            "session_id": "oturum_a",
            "decision_point_id": "T01",
            "status": "PLAN_FOUND",
            "operation_count": 1,
            "start_state": baslangic,
            "target_state": hedef,
            "ordered_actions": aday,
        }
    ]
    referanslar = [
        {
            "session_id": "oturum_a",
            "decision_point_id": "T01",
            "reference_plan_valid": True,
            "reference_operation_count": 3,
            "reference_actions": referans_adim,
            "start_state": baslangic,
            "target_state": hedef,
        }
    ]
    recete = _kapali_recete()
    sonuc = duzeltme_metrikleri(planlar, referanslar, recete)
    assert sonuc["fiziksel_gecerli"] == 1
    assert sonuc["gecerli_plan_orani"] == 1
    assert sonuc["plan_gecerlilik_orani"] == 1
    assert sonuc["islem_sayisi"] == 1
    assert sonuc["islem_tasarrufu"] == 2
    referanslar[0]["target_state"] = dict(baslangic)
    uyumsuz = duzeltme_metrikleri(planlar, referanslar, recete)
    assert uyumsuz["fiziksel_gecerli"] == 1
    assert uyumsuz["tasarruf_uyumsuz"] == 1
    assert uyumsuz["islem_tasarrufu"] is None
    assert uyumsuz["degerlendirilen"] == 1
    planlar[0]["reference_operation_count"] = 3
    _hata(lambda: duzeltme_metrikleri(planlar, referanslar, recete), "gercek_cevap_sizintisi")


def test_sonuc_yok_paydada_kalir():
    planlar = [
        {"session_id": "oturum_a", "decision_point_id": "T01", "status": None}
    ]
    referanslar = [
        {"session_id": "oturum_a", "decision_point_id": "T01", "reference_plan_valid": False}
    ]
    sonuc = duzeltme_metrikleri(planlar, referanslar, _uretim_recetesi())
    assert sonuc["sonuc_yok"] == 1
    assert sonuc["degerlendirilen"] == 1
    assert sonuc["plan_bulunma_orani"] == 0
    assert sonuc["gecerli_plan_orani"] == 0
    assert sonuc["plan_gecerlilik_orani"] is None


def test_verify_f1_disinda():
    dogrulama = dogrulama_metrikleri(
        [
            {"session_id": "oturum_a", "decision_point_id": "T01", "result": "SUCCESS"},
            {"session_id": "oturum_a", "decision_point_id": "T02", "result": "FAILED"},
            {"session_id": "oturum_a", "decision_point_id": "T03", "result": "UNVERIFIED"},
            {"session_id": "oturum_a", "decision_point_id": "T04", "result": None},
        ]
    )
    assert dogrulama["SUCCESS"] == 1
    assert dogrulama["FAILED"] == 1
    assert dogrulama["UNVERIFIED"] == 1
    assert dogrulama["mesaj_yok"] == 1
    assert dogrulama["basari_orani"] == 1 / 4
    assert dogrulama["f1_disi"] is True
    rapor = degerlendirme_hazirla(
        [_beklenen(["E01"])],
        {"D": [_tahmin(["E01"], "D", "decision_engine")]},
        dogrulamalar=[
            {"session_id": "oturum_a", "decision_point_id": "T01", "result": "FAILED"}
        ],
    )
    assert rapor["deneyler"]["D"]["micro_f1"] == 1
    assert rapor["dogrulama"]["FAILED"] == 1
    assert rapor["resmi_sonuc"] is False
    assert "fps" not in rapor


def test_resmi_sonuc_yazilmaz():
    kosul = resmi_kosullar()
    assert kosul["bagimsiz_test"] is False
    assert kosul["calisan_model"] is True
    metrik = hesapla(
        [_beklenen(["E01"])],
        [_tahmin(["E01"], "D", "decision_engine")],
        "D",
    )
    govde = sonuc_govdesi(metrik)
    assert govde["metrik_adi"] == "micro_f1"
    assert govde["metrik_degeri"] == 1
    assert govde["ornek_sayisi"] == metrik["karar_noktasi_sayisi"] == 1
    assert "fps" not in govde
    evren = hesapla(
        [_beklenen(["E01", "E02"])],
        [_tahmin(["E01"], "A", "yolo")],
        "A",
    )
    govde_evren = sonuc_govdesi(evren)
    assert govde_evren["ornek_sayisi"] == 1
    assert govde_evren["ek_metrikler"]["tp"] + govde_evren["ek_metrikler"]["fn"] == 2
    assert "gecikme_p95_ms" not in govde
    with tempfile.TemporaryDirectory() as klasor:
        hedef = Path(klasor) / "sonuc.json"
        _hata(lambda: sonuc_yaz(hedef, metrik, kosul), "bagimsiz_test_yok")
        assert not hedef.exists()
        _hata(
            lambda: sonuc_yaz(hedef, metrik, {"temsil": True, "bagimsiz_test": True, "calisan_model": True}),
            "temsil_skor_yazilmaz",
        )
        assert not hedef.exists()


def test_kurtarma_dosyalari_beklenen_okumaz():
    for yol in (KOK / "src" / "recovery").glob("*.py"):
        assert "expected.json" not in yol.read_text(encoding="utf-8")


def main():
    test_deneyler_ayni_noktada()
    test_gercek_cevap_sizintisi()
    test_arama_siniri_cozum_degildir()
    test_plan_found_fiziksel_degildir()
    test_islem_tasarrufu_ayni_durum()
    test_sonuc_yok_paydada_kalir()
    test_verify_f1_disinda()
    test_resmi_sonuc_yazilmaz()
    test_kurtarma_dosyalari_beklenen_okumaz()
    print("degerlendirme testleri gecti")


if __name__ == "__main__":
    main()
