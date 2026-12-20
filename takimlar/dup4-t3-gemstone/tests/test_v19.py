"""V19 model dosyası, Windows etiket yolu ve tespit değerlendirmesi.

    py -3 tests/test_v19.py
"""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "training" / "v19"))

from unittest import mock

import degerlendir
from degerlendir import esle, kutu_iou, olc


def test_model_ozetleri():
    beklenen = {
        "v19_best.onnx": "a83b130f5a8a6d924443677f83c9f02dcc7f1b1151b33be21776d7303e35229d",
        "v19_best.pt": "54365719df9cd14a13e45b69814a0748f3272067207f0dfa3837712be6821013",
    }
    for ad, ozet in beklenen.items():
        yol = KOK / "model" / ad
        assert yol.is_file()
        assert hashlib.sha256(yol.read_bytes()).hexdigest() == ozet


def test_windows_etiket_yolu():
    from kutu import etiket_yolu, gt

    goruntu = KOK / "training" / "v19" / "veri" / "images" / "test" / "p00_s16_0.jpg"
    if not goruntu.is_file():
        return  # training/v19/veri yalnız yereldedir, depoya konmaz
    etiket = etiket_yolu(goruntu)
    assert etiket.is_file()
    assert "labels" in etiket.parts
    kutular = gt(str(goruntu))
    assert {ad for ad, _ in kutular} == {"shaft", "washer", "circlip", "cover"}


def test_kutu_esleme():
    assert kutu_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    dogru, fazla, kacan = esle(
        [("shaft", [0, 0, 10, 10])],
        [{"name": "shaft", "bbox": [0, 0, 10, 10], "confidence": 0.9}],
    )
    assert (dogru, fazla, kacan) == (1, 0, 0)


def test_degerlendirme_bir_ornek():
    kaynak = KOK / "test-seti"
    with tempfile.TemporaryDirectory() as klasor:
        kok = Path(klasor)
        (kok / "goruntuler").mkdir()
        (kok / "etiketler").mkdir()
        ornek = next((kaynak / "goruntuler").glob("p00_s16_0.jpg"))
        (kok / "goruntuler" / ornek.name).write_bytes(ornek.read_bytes())
        (kok / "etiketler" / "p00_s16_0.txt").write_text(
            (kaynak / "etiketler" / "p00_s16_0.txt").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (kok / "siniflar.txt").write_text((kaynak / "siniflar.txt").read_text(encoding="utf-8-sig"), encoding="utf-8")
        sonuc, tahminler = olc(kok, KOK / "model" / "v19_best.onnx")
    assert sonuc["metrik_adi"] == "f1"
    assert sonuc["ornek_sayisi"] == 1
    assert sonuc["ek_metrikler"]["kacan"] == 0
    assert tahminler["p00_s16_0.jpg"]
    assert (KOK / "degerlendir.sh").read_text(encoding="utf-8").find("v19_best.onnx") > 0


def test_o1_izi():
    with mock.patch("platform.system", return_value="Linux"), \
            mock.patch("platform.machine", return_value="aarch64"), \
            mock.patch.object(degerlendir.Path, "is_file", return_value=True):
        assert degerlendir.o1_uzerinde()
    with mock.patch("platform.system", return_value="Linux"), \
            mock.patch("platform.machine", return_value="x86_64"):
        assert not degerlendir.o1_uzerinde()
    with mock.patch("platform.system", return_value="Linux"), \
            mock.patch("platform.machine", return_value="aarch64"), \
            mock.patch.object(degerlendir.Path, "is_file", return_value=False):
        assert not degerlendir.o1_uzerinde()


if __name__ == "__main__":
    test_model_ozetleri()
    test_windows_etiket_yolu()
    test_kutu_esleme()
    test_degerlendirme_bir_ornek()
    test_o1_izi()
    print("v19 testleri gecti")
