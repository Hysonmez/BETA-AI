"""Segman geometrisi. Etiket karar motoruna verilmez.

    py -3 tests/test_segman_geometri.py
"""

import sys
import unittest
from pathlib import Path

import cv2

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from vision.runtime import oturum_al, tespit
from vision.segman_geometri import analiz, birlestir, gozleme_uygula


MODEL = KOK / "gelistirme" / "v21" / "kosu" / "v21_best.onnx"
UZUN = KOK / "gelistirme" / "v24" / "veri" / "uzun_oturum"


def _kare(oturum, ad):
    if not UZUN.is_dir():
        raise unittest.SkipTest("v24 uzun oturum kareleri yerel arsivdedir, depoya girmez")
    yol = UZUN / oturum / ad
    goruntu = cv2.imread(str(yol))
    assert goruntu is not None
    net = oturum_al(str(MODEL))
    kutular = tespit(net, goruntu, 0.5)
    return goruntu, kutular


def test_ortulu_yuva_bos_yazmaz():
    for ad in ("T14.jpg", "T18.jpg", "T20.jpg"):
        goruntu, kutular = _kare("ortulu_yuva", ad)
        sonuc = analiz(goruntu, kutular)
        birlesik = birlestir(kutular, sonuc)
        assert sonuc["durum"] != "bos"
        assert birlesik["durum"] != "bos"
        assert birlesik["durum"] != "dolu"


def test_eksik_segmanda_yanlis_dolu_yok():
    for ad in ("T12.jpg", "T16.jpg", "T04.jpg"):
        oturum = "segman_takma" if ad == "T04.jpg" else "eksik_segman"
        goruntu, kutular = _kare(oturum, ad)
        sonuc = analiz(goruntu, kutular)
        assert birlestir(kutular, sonuc)["durum"] != "dolu"


def test_geometri_karar_kodu_yazmaz():
    goruntu, kutular = _kare("ortulu_yuva", "T18.jpg")
    satir = [{"part_id": "circlip_1", "visibility": "UNKNOWN", "bbox": None, "confidence": None}]
    yeni, kayit = gozleme_uygula(satir, goruntu, kutular, {"yuvalar": {"circlip": {"durum": "yetersiz"}}})
    assert kayit["karar_girdisi"] is False
    assert "error_code" not in kayit
    assert yeni[0]["visibility"] == "UNKNOWN"


def test_yuva_bos_geometri_dogrulamazsa_unknown():
    satir = [{"part_id": "circlip_1", "visibility": "VISIBLE", "bbox": None, "confidence": None, "yuva": "bos"}]
    goruntu, kutular = _kare("dogru_montaj", "T01.jpg")
    yeni, kayit = gozleme_uygula(satir, goruntu, kutular, {"yuvalar": {"circlip": {"durum": "bos"}}})
    assert kayit["karar_girdisi"] is False
    assert yeni[0]["visibility"] == "UNKNOWN"
    assert yeni[0].get("yuva") != "bos"


def test_ortu_gozlemi_eksik_yazmaz():
    goruntu, kutular = _kare("ortulu_yuva", "T18.jpg")
    satir = [{"part_id": "circlip_1", "visibility": "UNKNOWN", "bbox": None, "confidence": None}]
    yeni, kayit = gozleme_uygula(satir, goruntu, kutular, {"yuvalar": {"circlip": {"durum": "gorunur"}}})
    assert kayit["karar_girdisi"] is False
    assert yeni[0].get("bbox") is None
    assert yeni[0]["visibility"] in ("OCCLUDED", "UNKNOWN")


if __name__ == "__main__":
    if not UZUN.is_dir():
        print("atlandi: v24 uzun oturum kareleri yerel arsivdedir, depoya girmez")
        sys.exit(0)
    test_ortulu_yuva_bos_yazmaz()
    test_eksik_segmanda_yanlis_dolu_yok()
    test_geometri_karar_kodu_yazmaz()
    test_ortu_gozlemi_eksik_yazmaz()
    test_yuva_bos_geometri_dogrulamazsa_unknown()
    print("ok")
