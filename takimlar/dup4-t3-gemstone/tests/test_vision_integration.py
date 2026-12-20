"""V19 gözlemi, mevcut karar motoru ve veri sızıntısı.

    py -3 tests/test_vision_integration.py
"""

import sys
import unittest
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from app import KararBaglanti
from decision.tespit import parca_kaniti
from vision.demo_kayit import altyapi
from vision.olcum import tidl_durumu
from vision.runtime import oturum_al, tespit
from vision.senaryo import senaryolar
from vision.sizinti import kesisim


def test_sinif_ve_kosullu_rulman():
    net = oturum_al(str(KOK / "model" / "v19_best.onnx"), "cpu")
    import cv2 as cv

    kare = cv.imread(str(KOK / "test-seti" / "goruntuler" / "s59_v8_kare_0055.jpg"))
    assert tespit(net, kare, 0.5)
    assert any(aday["name"] == "bearing" for aday in tespit(net, kare, 0.5))
    yesil = cv.imread(str(KOK / "test-seti" / "goruntuler" / "yesil.png"))
    miller = [aday for aday in tespit(net, yesil, 0.5) if aday["name"] == "shaft"]
    assert len(miller) == 1
    assert {aday["name"] for aday in tespit(net, yesil, 0.5)} <= {"shaft", "bearing", "washer", "circlip", "cover"}


def test_senaryo_hata_yazmaz():
    goruntu = KOK / "test-seti" / "goruntuler" / "p00_s16_0.jpg"
    sonuc = senaryolar(goruntu)
    for ad in ("yetersiz", "e01", "e02", "e03", "e04", "recheck"):
        assert sonuc[ad]["error_codes"] == []
        assert sonuc[ad]["risk"] == "UNVERIFIED"
        assert all(parca["gap_mm"] is None for parca in sonuc[ad]["parts"])
        assert all(durum == "UNKNOWN" for durum in sonuc[ad]["assembly_state"])
    assert all(parca["visibility"] == "UNKNOWN" for parca in sonuc["yetersiz"]["parts"])
    assert any(parca["bbox"] and parca["visibility"] == "VISIBLE" for parca in sonuc["e01"]["parts"])
    assert sonuc["e04"]["event_type"] == "CLOSE"
    assert sonuc["recheck"]["event_type"] == "RECHECK"
    assert sonuc["kalibrasyon"] is False
    assert parca_kaniti({"bbox": None, "visibility": "VISIBLE"})["yok"] is False
    assert tidl_durumu()["durum"] == "NOT_TESTED"
    assert KararBaglanti().hazir() is False
    kamera = altyapi()
    assert kamera["kare_yazildi"] is False
    assert kamera["demo"] is False
    assert kamera["o1_olcumu"] is False
    assert not (KOK / "kayitlar" / "demo").exists()


def test_test_egitim_kesisimi_yok():
    if not (KOK / "training" / "v19" / "veri" / "images" / "train").is_dir():
        raise unittest.SkipTest("eğitim görüntüleri depoda yok (.gitignore)")
    assert sum(1 for yol in (KOK / "training" / "v19" / "veri" / "images" / "train").glob("*") if yol.suffix.lower() in {".jpg", ".jpeg", ".png"}) == 2026
    assert sum(1 for yol in (KOK / "test-seti" / "goruntuler").glob("*") if yol.suffix.lower() in {".jpg", ".jpeg", ".png"}) == 301
    sonuc = kesisim(
        KOK / "training" / "v19" / "veri" / "images" / "train",
        KOK / "test-seti" / "goruntuler",
    )
    assert sonuc["ad"] == []
    assert sonuc["ozet"] == []
    val = kesisim(
        KOK / "training" / "v19" / "veri" / "images" / "val",
        KOK / "test-seti" / "goruntuler",
    )
    assert val["ad"] == []
    assert val["ozet"] == []


if __name__ == "__main__":
    test_sinif_ve_kosullu_rulman()
    test_senaryo_hata_yazmaz()
    test_test_egitim_kesisimi_yok()
    print("gorsel entegrasyon testleri gecti")
