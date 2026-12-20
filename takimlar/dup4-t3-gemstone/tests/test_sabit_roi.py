"""Sabit ROI modu. ORB yoluna dokunmaz. Eşik test görüntüsünden öğrenilmez."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from decision.karar import karar_uret
from evaluation.test_recetesi import test_recetesi as recete_al
from vision.sabit_roi import ayrim, sabit_karar
from vision.yuva import degerlendir


def _halka(parlak):
    goruntu = np.zeros((80, 80, 3), np.uint8)
    cv.circle(goruntu, (40, 40), 28, (parlak, parlak, parlak), 6)
    return goruntu


def _dolu():
    goruntu = np.full((80, 80, 3), 30, np.uint8)
    cv.circle(goruntu, (40, 40), 24, (210, 210, 210), -1)
    return goruntu


def _profil(ayrim_var=True, esik=0.05):
    return {
        "mod": "fixed_calibrated_roi",
        "dogrulanmis": True,
        "sentetik": True,
        "fiziksel_olcum": False,
        "mil_merkez": [0, 0],
        "mil_eksen": [1, 0],
        "rulman_merkez": [10, 10],
        "rulman_cap": 8,
        "govde_esik": -1.0,
        "govde_referans": np.zeros((64, 64, 3), np.uint8),
        "govde_noktalari": [[20, 20], [40, 20], [20, 40], [40, 40]],
        "parca_esik": {"washer": {"yontem": "ncc_fark", "esik": esik, "ayrim": ayrim_var}},
        "referanslar": {"washer": {"bos": [_halka(180), _halka(200)], "dolu": [_dolu(), _dolu()]}},
    }


def _tespit(ad=None):
    if ad is None:
        return []
    return [{"name": ad, "bbox": [20, 20, 60, 60], "confidence": 0.9}]


def test_orb_yolu_ayri_kalir():
    rapor = degerlendir(np.zeros((64, 64, 3), np.uint8), [], {"dogrulanmis": False, "yuvalar": {}})
    assert rapor["yuvalar"]["washer"]["durum"] != "bos"


def test_bos_referans_bos_yazar():
    kayit = sabit_karar(_halka(190), _tespit(), _profil(), {}, "washer", [0, 0, 80, 80])
    assert kayit["durum"] == "bos"
    assert kayit["yontemler"]["ncc_fark"] is not None


def test_yolo_celiskisi_eksik_yazmaz():
    kayit = sabit_karar(_halka(190), _tespit("washer"), _profil(), {}, "washer", [0, 0, 80, 80])
    assert kayit["durum"] == "yetersiz"
    assert kayit["celiski"] == "yolo_kutu_roi_bos"


def test_buyuk_kutu_yuvayi_kaplar():
    profil = _profil()
    profil["parca_esik"]["washer"]["ayrim"] = False
    kayit = sabit_karar(_dolu(), _tespit("washer"), profil, {}, "washer", [30, 30, 20, 20])
    assert kayit["durum"] == "dolu"
    assert "Eksiklik yazilmadi" in kayit["gerekce"]


def test_ayrim_yoksa_kutu_yoklugu_eksiklik_degildir():
    kayit = sabit_karar(_halka(190), _tespit(), _profil(ayrim_var=False), {}, "washer", [0, 0, 80, 80])
    assert kayit["durum"] == "yetersiz"
    assert "ayrim" in kayit["gerekce"]


def test_govde_uyusmazsa_unknown():
    profil = _profil()
    profil["govde_esik"] = 0.99
    profil["govde_referans"] = np.full((64, 64, 3), 255, np.uint8)
    kayit = sabit_karar(_halka(190), _tespit(), profil, {}, "washer", [0, 0, 80, 80])
    assert kayit["durum"] == "yetersiz"
    assert kayit["govde"]["guvenilir"] is False


def test_yetersiz_yuva_kutuyu_full_yapmaz():
    from vision.yuva import uygula

    satirlar = [
        {
            "part_id": "washer_1",
            "bbox": [10, 10, 40, 40],
            "confidence": 0.91,
            "visibility": "VISIBLE",
        }
    ]
    rapor = {"yuvalar": {"washer": {"durum": "yetersiz", "gerekce": "Govde kontrol noktasi kalibrasyonla uyusmuyor."}}}
    uygula(satirlar, rapor)
    assert satirlar[0]["visibility"] == "UNKNOWN"
    assert satirlar[0]["bbox"] is None


def test_kalibrasyon_ayrimi_ortusmede_yok():
    assert ayrim({"bos": [0.1, 0.2], "dolu": [0.15, 0.3], "ortulu": []})["ayrim"] is False
    assert ayrim({"bos": [0.4, 0.5], "dolu": [0.0, 0.1], "ortulu": [0.45]})["ayrim"] is False
    secim = ayrim({"bos": [0.4, 0.6], "dolu": [0.0, 0.1], "ortulu": [-0.2]})
    assert secim["ayrim"] is True
    assert secim["esik"] == 0.25


def test_ilk_kare_e01_beklemez():
    """Sözleşme iki görünür boş kayıt ister. İlk karede E01 beklenmez."""
    recete = recete_al()
    hafiza = None
    kodlar = []
    for sira, kare in enumerate(("T01", "T02")):
        gozlem = _gozlem(kare, (sira + 1) * 1000, bos=True)
        hafiza, karar = karar_uret(recete, gozlem, hafiza)
        kodlar.append(karar["error_codes"])
    assert kodlar[0] == []
    assert "E01" in kodlar[1]


def _gozlem(kare, zaman, bos):
    parcalar = []
    kimlikler = (
        ("shaft_1", 0, "shaft", "shaft_seat"),
        ("bearing_1", 1, "bearing", "bearing_seat"),
        ("washer_1", 2, "washer", "washer_seat"),
        ("circlip_1", 3, "circlip", "circlip_seat"),
        ("cover_1", 4, "cover", "cover_seat"),
    )
    for kimlik, sinif, ad, bolge in kimlikler:
        eksik = bos and kimlik == "washer_1"
        parcalar.append(
            {
                "part_id": kimlik,
                "region_id": bolge,
                "class_id": sinif,
                "class_name": ad,
                "bbox": None if eksik else [10, 10, 20, 20],
                "confidence": None if eksik else 0.9,
                "visibility": "VISIBLE",
                "gap_mm": None,
                "evidence_id": "ev_{0}_{1}".format(kimlik, kare),
            }
        )
    return {
        "schema_version": "1.3.0",
        "session_id": "sabit-roi",
        "decision_point_id": kare,
        "frame_id": "kare_{0}".format(kare),
        "timestamp_ms": zaman,
        "source": "representative",
        "event_type": "OBSERVE",
        "image": {"width": 80, "height": 80},
        "parts": parcalar,
    }


if __name__ == "__main__":
    test_orb_yolu_ayri_kalir()
    test_bos_referans_bos_yazar()
    test_yolo_celiskisi_eksik_yazmaz()
    test_buyuk_kutu_yuvayi_kaplar()
    test_ayrim_yoksa_kutu_yoklugu_eksiklik_degildir()
    test_govde_uyusmazsa_unknown()
    test_yetersiz_yuva_kutuyu_full_yapmaz()
    test_kalibrasyon_ayrimi_ortusmede_yok()
    test_ilk_kare_e01_beklemez()
    print("sabit_roi_tamam")
