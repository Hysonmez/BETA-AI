"""Sentetik montaj oturumu. Resmî skor üretmez.

    py -3 tests/test_sentetik_montaj.py
"""

import json
import sys
import tempfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from app import KararBaglanti
from evaluation.init import resmi_kosullar
from evaluation.runner import calistir
from evaluation.sentetik import olc, olustur, senaryolar


def test_uretim_recetesi_olculmemis():
    recete = json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))
    assert recete["verification"]["status"] == "UNVERIFIED"
    assert recete["verification"]["tolerances_measured"] is False
    assert recete["production_plan_allowed"] is False
    assert recete["sequence"]["part_ids"] == []
    olcu = recete["geometry_requirements"][0]
    assert olcu["status"] == "UNMEASURED"
    assert olcu["tolerance_mm"] is None
    assert KararBaglanti(recete).hazir() is True
    assert KararBaglanti().hazir() is False
    gozlem = _gozlem()
    karar = KararBaglanti(recete).karar(gozlem)
    assert karar["producer"] == "decision_engine"
    assert karar["error_codes"] == []
    assert karar["risk"] == "UNVERIFIED"
    assert all(parca["gap_mm"] is None for parca in gozlem["parts"])


def test_sentetik_skor_resmi_degil():
    with tempfile.TemporaryDirectory() as klasor:
        kok = olustur(Path(klasor))
        assert (kok / "goruntuler").exists() is False
        assert (kok / "manifest.json").is_file()
        oturumlar = {senaryo["oturum"] for senaryo in senaryolar()}
        assert len(oturumlar) == 10
        for oturum in oturumlar:
            assert (kok / oturum / "frames").is_dir()
            assert (kok / oturum / "expected.json").is_file()
            oturum_manifest = json.loads((kok / oturum / "manifest.json").read_text(encoding="utf-8"))
            assert oturum_manifest["role"] == "synthetic_session"
            assert oturum_manifest["physical_data_collected"] is False
            assert oturum_manifest["camera"] is False
            assert "error_codes" not in oturum_manifest
            gozlem = json.loads(next((kok / oturum / "observations").glob("*.json")).read_text(encoding="utf-8"))
            assert "error_codes" not in gozlem
        rapor = olc(kok)
        assert rapor["resmi_sonuc"] is False
        assert rapor["sentetik"] is True
        for ad in ("A", "B", "C", "D"):
            deney = rapor["deneyler"][ad]
            assert deney["fp"] == 0
            assert set(deney["kodlar"]) == {"E01", "E02", "E03", "E04"}
        assert rapor["deneyler"]["C"]["tp"] == 4
        assert rapor["deneyler"]["C"]["fn"] == 0
        assert rapor["deneyler"]["C"]["micro_f1"] == 1
        assert rapor["deneyler"]["D"]["micro_f1"] == 1
        assert rapor["deneyler"]["A"]["fn"] == 1
        assert rapor["deneyler"]["A"]["kodlar"]["E03"]["fn"] == 1
        assert rapor["deneyler"]["C"]["kodlar"]["E01"]["tp"] == 3
        assert rapor["deneyler"]["C"]["kodlar"]["E03"]["tp"] == 1
        assert rapor["deneyler"]["C"]["kodlar"]["E02"]["fn"] == 0
        assert rapor["deneyler"]["C"]["kodlar"]["E04"]["fn"] == 0
        duzeltme = next(kayit for kayit in rapor["oturumlar"] if kayit["session_id"] == "session_duzeltme")
        assert duzeltme["gercek_basari"] is False
        kod = calistir(kok, Path(klasor) / "cikti")
        assert kod == 1
        durum = json.loads((Path(klasor) / "cikti" / "sonuc.durum.json").read_text(encoding="utf-8"))
        assert durum["resmi_sonuc"] is False
        assert durum["neden"] == "bagimsiz_test_yok"


def test_tespit_seti_kare_daire_kapisi():
    kosul = resmi_kosullar(KOK / "test-seti", KOK / "model")
    assert kosul["neden"] == "kare_daire_seti"
    assert kosul["bagimsiz_test"] is False
    assert not (KOK / "test-seti" / "manifest.json").exists()


def _gozlem():
    parcalar = []
    for kimlik, sinif, ad, bolge in (
        ("shaft_1", 0, "shaft", "shaft_seat"),
        ("bearing_1", 1, "bearing", "bearing_seat"),
        ("washer_1", 2, "washer", "washer_seat"),
        ("circlip_1", 3, "circlip", "circlip_seat"),
        ("cover_1", 4, "cover", "cover_seat"),
    ):
        parcalar.append(
            {
                "part_id": kimlik,
                "region_id": bolge,
                "class_id": sinif,
                "class_name": ad,
                "bbox": [10, 10, 20, 20],
                "confidence": 0.9,
                "visibility": "VISIBLE",
                "gap_mm": None,
                "evidence_id": "ev_{0}".format(kimlik),
            }
        )
    return {
        "schema_version": "1.3.0",
        "session_id": "recete",
        "decision_point_id": "T01",
        "frame_id": "frame_001",
        "timestamp_ms": 1000,
        "source": "representative",
        "event_type": "OBSERVE",
        "image": {"width": 64, "height": 64},
        "parts": parcalar,
    }


if __name__ == "__main__":
    test_uretim_recetesi_olculmemis()
    test_sentetik_skor_resmi_degil()
    test_tespit_seti_kare_daire_kapisi()
    print("sentetik montaj testleri gecti")
