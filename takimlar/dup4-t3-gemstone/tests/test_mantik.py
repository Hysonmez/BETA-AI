"""Karar mantığı ve fiziksel kayıt iskeleti. Resmî skor değildir.

    py -3 tests/test_mantik.py
"""

import json
import sys
import tempfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from app import KararBaglanti
from evaluation.mantik import _gozlem, _test_recetesi, calistir
from vision.fiziksel_kayit import baslat, bitir, olay_kaydet


def test_mantik_kodlari_ayrilir():
    rapor = calistir()
    assert rapor["resmi_sonuc"] is False
    assert rapor["yolo"] is False
    assert rapor["fiziksel_olcum"] is False
    c = rapor["deneyler"]["C"]
    assert c["fp"] == 0
    assert c["fn"] == 0
    assert c["micro_f1"] == 1
    assert rapor["deneyler"]["A"]["micro_f1"] < rapor["deneyler"]["B"]["micro_f1"]
    assert rapor["deneyler"]["B"]["micro_f1"] < c["micro_f1"]
    assert rapor["deneyler"]["D"]["micro_f1"] == 1
    mcra = rapor["mcra"]
    assert mcra["hata_kodlari"] == ["E01"]
    assert mcra["plan"] == "PLAN_FOUND"
    assert mcra["adimlar"] == ["INSTALL"]
    assert mcra["kanitsiz_sonuc"] == "UNVERIFIED"
    assert mcra["kanitli_sonuc"] == "SUCCESS"
    assert mcra["gercek_basari"] is False
    assert mcra["segman"]["hata_kodlari"] == ["E01"]
    assert mcra["segman"]["adimlar"] == ["INSTALL:circlip_1"]
    assert mcra["segman"]["kanitsiz"] == "UNVERIFIED"
    assert mcra["segman"]["kanitli"] == "SUCCESS"
    assert mcra["sira"]["hata_kodlari"] == ["E03"]
    assert mcra["sira"]["adimlar"] == [
        "REMOVE:washer_1",
        "INSTALL:bearing_1",
        "INSTALL:washer_1",
    ]
    assert mcra["sira"]["kanitsiz"] == "UNVERIFIED"
    assert mcra["sira"]["kanitli"] == "SUCCESS"
    assert mcra["konum"]["hata_kodlari"] == ["E02"]
    assert mcra["konum"]["bearing"] == "PARTIAL"
    assert mcra["konum"]["plan"] == "PLAN_FOUND"
    assert mcra["konum"]["adimlar"] == ["ADJUST:bearing_1"]
    assert mcra["konum"]["kanitsiz"] == "UNVERIFIED"
    assert mcra["konum"]["kanitli"] == "SUCCESS"
    assert rapor["deneyler"]["C"]["kodlar"]["E02"]["tp"] == 2
    assert rapor["deneyler"]["A"]["kodlar"]["E02"]["tp"] == 0
    mil = next(kayit for kayit in rapor["oturumlar"] if kayit["session_id"] == "e01_mil_sirada_yok")
    assert mil["karar"] == [[], []]


def test_ayni_kare_ikinci_kanit_degil():
    recete = _test_recetesi()
    durum = {
        "shaft_1": "VISIBLE",
        "bearing_1": "VISIBLE",
        "washer_1": "BOS",
        "circlip_1": "UNKNOWN",
        "cover_1": "UNKNOWN",
    }
    ilk = _gozlem("T01", 1000, durum, "OBSERVE", "kare")
    tekrar = _gozlem("T02", 3000, durum, "OBSERVE", "kare")
    tekrar["frame_id"] = ilk["frame_id"]
    bag = KararBaglanti(recete)
    assert bag.hafiza is None
    bag.karar(ilk)
    karar = bag.karar(tekrar)
    assert karar["error_codes"] == []
    assert karar["parts"][2]["assembly_state"] == "UNKNOWN"
    yeni = KararBaglanti(recete)
    assert yeni.hafiza is None


def test_fiziksel_bayrak_kapali():
    with tempfile.TemporaryDirectory() as klasor:
        oturum = baslat(klasor, "toplama_001")
        manifest = olay_kaydet(
            oturum,
            {"decision_point_id": "T01", "timestamp_ms": 1000, "event_type": "OBSERVE", "frame_id": None},
        )
        assert manifest["physical_data_collected"] is False
        assert manifest["camera"] is False
        biten = bitir(oturum)
        assert biten["physical_data_collected"] is False
        assert biten["bitti"] is True
        sablon = json.loads((oturum / "expected.sablon.json").read_text(encoding="utf-8"))
        assert sablon["decision_points"] == []
        assert not (oturum / "expected.json").exists()
        assert (oturum / "gerceklesen.json").is_file()
        assert (oturum / "etiket").is_dir()
        gercek = json.loads((oturum / "gerceklesen.json").read_text(encoding="utf-8"))
        assert gercek["kararlar"] == []
        assert gercek["resmi_sonuc"] is False


if __name__ == "__main__":
    test_mantik_kodlari_ayrilir()
    test_fiziksel_bayrak_kapali()
    print("mantik testleri gecti")
