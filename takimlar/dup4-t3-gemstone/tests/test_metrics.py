"""Micro F1 sayaçları. Temsilî kayıtlar dosyaya yazılmaz.

    py -3 tests/test_metrics.py
"""

import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from evaluation.init import DegerlendirmeHatasi
from evaluation.metrics import hesapla
from evaluation.report import sonuc_govdesi


def _beklenen(kodlar, nokta="T01", oturum="oturum_a"):
    return {
        "role": "evaluation_only",
        "session_id": oturum,
        "decision_points": [
            {"decision_point_id": nokta, "frame_id": "kare_1", "error_codes": kodlar}
        ],
    }


def _tahmin(kodlar, deney, producer, nokta="T01", oturum="oturum_a"):
    return {
        "session_id": oturum,
        "experiment": deney,
        "producer": producer,
        "decision_points": [
            {"decision_point_id": nokta, "error_codes": kodlar}
        ],
    }


def _hata(cagri, kod):
    try:
        cagri()
    except DegerlendirmeHatasi as exc:
        assert exc.kod == kod
    else:
        raise AssertionError(kod)


def test_mukemmel_tahmin():
    sonuc = hesapla(
        [_beklenen(["E01", "E03"])],
        [_tahmin(["E01", "E03"], "C", "decision_engine")],
        "C",
    )
    assert sonuc["tp"] == 2
    assert sonuc["fp"] == 0
    assert sonuc["fn"] == 0
    assert sonuc["precision"] == 1
    assert sonuc["recall"] == 1
    assert sonuc["micro_f1"] == 1
    assert sonuc["kodlar"]["E02"]["f1"] is None
    assert sonuc["hata_evreni"] == ["E01", "E02", "E03", "E04"]


def test_yanlis_pozitif():
    sonuc = hesapla(
        [_beklenen([])],
        [_tahmin(["E01"], "A", "yolo")],
        "A",
    )
    assert sonuc["tp"] == 0
    assert sonuc["fp"] == 1
    assert sonuc["fn"] == 0
    assert sonuc["precision"] == 0
    assert sonuc["recall"] is None
    assert sonuc["micro_f1"] == 0


def test_yanlis_negatif():
    sonuc = hesapla(
        [_beklenen(["E01"])],
        [_tahmin([], "A", "yolo")],
        "A",
    )
    assert sonuc["fp"] == 0
    assert sonuc["fn"] == 1
    assert sonuc["precision"] is None
    assert sonuc["recall"] == 0
    assert sonuc["micro_f1"] == 0
    assert sonuc["kodlar"]["E01"]["fn"] == 1


def test_bos_kume_payda_sifir():
    sonuc = hesapla(
        [_beklenen([])],
        [_tahmin([], "C", "decision_engine")],
        "C",
    )
    assert sonuc["tp"] == 0
    assert sonuc["fp"] == 0
    assert sonuc["fn"] == 0
    assert sonuc["micro_f1"] is None
    assert sonuc["precision"] is None
    assert sonuc["recall"] is None
    _hata(lambda: sonuc_govdesi(sonuc), "sifir_payda")


def test_a_ayni_evreni_kullanir():
    sonuc = hesapla(
        [_beklenen(["E01", "E02"])],
        [_tahmin(["E01"], "A", "yolo")],
        "A",
    )
    assert sonuc["tp"] == 1
    assert sonuc["fn"] == 1
    assert sonuc["micro_f1"] == 2 / 3
    assert sonuc["kodlar"]["E02"]["fn"] == 1


def test_mukerrer_karar_noktasi():
    kayit = _beklenen(["E01"])
    kayit["decision_points"].append(
        {"decision_point_id": "T01", "frame_id": "kare_2", "error_codes": []}
    )
    _hata(
        lambda: hesapla([kayit], [_tahmin(["E01"], "A", "yolo")], "A"),
        "karar_noktasi_tekrarli",
    )


def test_eksik_karar_noktasi():
    beklenen = _beklenen(["E01"])
    beklenen["decision_points"].append(
        {"decision_point_id": "T02", "frame_id": "kare_2", "error_codes": []}
    )
    _hata(
        lambda: hesapla([beklenen], [_tahmin(["E01"], "A", "yolo")], "A"),
        "karar_noktasi_eksik",
    )


def test_eslesmeyen_karar_noktasi():
    tahmin = _tahmin(["E01"], "A", "yolo")
    tahmin["decision_points"].append({"decision_point_id": "T02", "error_codes": []})
    _hata(lambda: hesapla([_beklenen(["E01"])], [tahmin], "A"), "karar_noktasi_eslesmedi")


def test_eksik_oturum():
    ikinci = _beklenen(["E04"], nokta="T02", oturum="oturum_b")
    _hata(
        lambda: hesapla(
            [_beklenen(["E01"]), ikinci],
            [_tahmin(["E01"], "C", "decision_engine")],
            "C",
        ),
        "oturum_eksik",
    )


def test_gecersiz_deney():
    _hata(
        lambda: hesapla([_beklenen(["E01"])], [_tahmin(["E01"], "A", "yolo")], "Z"),
        "deney_gecersiz",
    )
    _hata(
        lambda: hesapla(
            [_beklenen(["E01", "E02"])],
            [_tahmin(["E01", "E02"], "A", "yolo")],
            "A",
        ),
        "deney_gecersiz",
    )


def main():
    test_mukemmel_tahmin()
    test_yanlis_pozitif()
    test_yanlis_negatif()
    test_bos_kume_payda_sifir()
    test_a_ayni_evreni_kullanir()
    test_mukerrer_karar_noktasi()
    test_eksik_karar_noktasi()
    test_eslesmeyen_karar_noktasi()
    test_eksik_oturum()
    test_gecersiz_deney()
    print("metrik testleri gecti")


if __name__ == "__main__":
    main()
