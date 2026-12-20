"""Pul yuva kuralı ve demonstrasyon sözleşmesi. Eşik gevşetilmez."""

import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from vision.pul_oturum import liste, olay_sirasi
from vision.sabit_roi import _kutu_yuvada, sabit_karar


def _profil():
    return {
        "mod": "fixed_calibrated_roi",
        "dogrulanmis": True,
        "mil_merkez": [0, 0],
        "mil_eksen": [1, 0],
        "rulman_merkez": [10, 10],
        "rulman_cap": 8,
        "govde_esik": -1.0,
        "govde_referans": np.zeros((64, 64, 3), np.uint8),
        "govde_noktalari": [[20, 20], [40, 20], [20, 40], [40, 40]],
        "parca_esik": {"washer": {"yontem": "ncc_fark", "esik": 0.05, "ayrim": False}},
        "referanslar": {"washer": {"bos": [], "dolu": []}},
    }


def test_yakin_sinif_yuvayi_dolu_saymaz():
    roi = [30, 30, 20, 20]
    tespit = [{"name": "bearing", "bbox": [20, 20, 60, 60], "confidence": 0.95}]
    assert _kutu_yuvada(tespit, "washer", roi) is False


def test_yarimdan_az_ortusme_dolu_saymaz():
    roi = [30, 30, 20, 20]
    tespit = [{"name": "washer", "bbox": [10, 30, 38, 50], "confidence": 0.95}]
    assert _kutu_yuvada(tespit, "washer", roi) is False
    kayit = sabit_karar(np.zeros((80, 80, 3), np.uint8), tespit, _profil(), {}, "washer", roi)
    assert kayit["durum"] != "dolu"


def test_yuva_merkezini_kaplayan_kutu_dolu_kalir():
    roi = [30, 30, 20, 20]
    tespit = [{"name": "washer", "bbox": [20, 20, 60, 60], "confidence": 0.95}]
    assert _kutu_yuvada(tespit, "washer", roi) is True


def test_kapak_olayi_yeniden_kontrolden_sonra_gelir():
    sirali = olay_sirasi(
        [
            {"zaman": 1, "olay": "OBSERVE"},
            {"zaman": 7, "olay": "CLOSE"},
            {"zaman": 8, "olay": "RECHECK"},
        ]
    )
    assert [k["olay"] for k in sirali] == ["OBSERVE", "RECHECK", "CLOSE"]


def test_demo_listesi_sabit_sonuc_tasimaz():
    kayit = liste()
    assert kayit["sentetik"] is True
    assert kayit["o1_basari"] is False
    assert "expected.json" not in str(kayit)
    assert {s["ad"] for s in kayit["senaryolar"]} >= {"basarili", "basarisiz", "belirsiz"}
    assert kayit["fiziksel_kamera_testi"] is False
    assert kayit["donanim"]["o1_basari"] is False
    assert kayit["donanim"]["model"] == "V20 CPU ONNX"
    assert "Fiziksel kamera testi değildir" in kayit["uyari"]
    assert kayit["donanim"]["o1_basari"] is False


def test_oturum_olcum_kart_basarisi_yazmaz():
    from vision.pul_performans import oturum_olcum

    olcum = oturum_olcum([{"sure_ms": 10.0}, {"sure_ms": 20.0}, {"sure_ms": 30.0}], 0.06, 0.0)
    assert olcum["fps"] == 50.0
    assert olcum["p95_ms"] == 30.0
    assert olcum["o1_basari"] is False
    assert olcum["fiziksel_kamera_testi"] is False


if __name__ == "__main__":
    test_yakin_sinif_yuvayi_dolu_saymaz()
    test_yarimdan_az_ortusme_dolu_saymaz()
    test_yuva_merkezini_kaplayan_kutu_dolu_kalir()
    test_kapak_olayi_yeniden_kontrolden_sonra_gelir()
    test_demo_listesi_sabit_sonuc_tasimaz()
    test_oturum_olcum_kart_basarisi_yazmaz()
    print("pul_oturum_tamam")
