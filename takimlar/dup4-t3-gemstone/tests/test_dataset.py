"""Veri seti iskeleti. Fiziksel görüntü üretmez ve Micro F1 hesaplamaz.

    py -3 tests/test_dataset.py
"""

import json
import sys
import tempfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "training" / "dataset"))

from split_dataset import ayir, sizinti
from validate_dataset import SINIFLAR, etiket_hatalari, yaml_hatalari
from validate_sessions import bagimsiz_test_dogrula, beklenen_hatalar


def test_sinif_kilidi_ve_etiket():
    yaml = (KOK / "training" / "dataset" / "data.yaml").read_text(encoding="utf-8")
    assert yaml_hatalari(yaml) == []
    assert "shaft" in yaml and "cover" in yaml
    temiz = etiket_hatalari("1 0.50 0.40 0.20 0.20\n")
    assert temiz == []
    assert etiket_hatalari("FULL 0.5 0.5 0.2 0.2\n")
    assert etiket_hatalari("5 0.5 0.5 0.2 0.2\n")
    assert etiket_hatalari("0 1.2 0.5 0.2 0.2\n")
    assert etiket_hatalari("0 0.1 0.5 0.4 0.2\n")
    assert etiket_hatalari("2 0.5 0.5 0 0.2\n")
    assert SINIFLAR[3] == "circlip"


def test_oturum_ayrimi_deterministik():
    kimlikler = ["s{0:02d}".format(sira) for sira in range(10)]
    ilk = ayir(kimlikler)
    ikinci = ayir(list(reversed(kimlikler)))
    assert ilk == ikinci
    assert ilk["uyarilar"] == []
    assert ilk["sayilar"] == {"train": 7, "val": 1, "test": 2}
    assert sizinti(ilk["gruplar"]) == []
    birlesik = []
    for ad in ("train", "val", "test"):
        birlesik.extend(ilk["gruplar"][ad])
    assert sorted(birlesik) == kimlikler
    kucuk = ayir(["a", "b", "c"])
    assert kucuk["uyarilar"]
    assert sizinti(kucuk["gruplar"]) == []


def test_bagimsiz_oturum_ve_kronoloji():
    uygun = {
        "role": "evaluation_only",
        "session_id": "session_001",
        "decision_points": [
            {"decision_point_id": "T01", "frame_id": "frame_001", "timestamp_ms": 0, "error_codes": []},
            {"decision_point_id": "T02", "frame_id": "frame_002", "timestamp_ms": 1000, "error_codes": ["E01"]},
        ],
    }
    assert beklenen_hatalar(uygun) == []
    bozuk = json.loads(json.dumps(uygun))
    bozuk["decision_points"][1]["timestamp_ms"] = 0
    assert any("kronolojik" in hata for hata in beklenen_hatalar(bozuk))
    with tempfile.TemporaryDirectory() as klasor:
        kok = Path(klasor)
        (kok / "manifest.json").write_text(
            json.dumps(
                {
                    "role": "independent_evaluation",
                    "physical_data_collected": False,
                    "sessions": [],
                }
            ),
            encoding="utf-8",
        )
        bos = bagimsiz_test_dogrula(kok)
        assert bos["hazir"] is False
        assert bos["hatalar"] == []
        assert any("henüz yok" in uyari for uyari in bos["uyarilar"])
        (kok / "session_001" / "frames").mkdir(parents=True)
        for kare in ("frame_001", "frame_002"):
            (kok / "session_001" / "frames" / (kare + ".txt")).write_text("", encoding="utf-8")
        (kok / "session_001" / "expected.json").write_text(json.dumps(uygun), encoding="utf-8")
        (kok / "manifest.json").write_text(
            json.dumps(
                {
                    "role": "independent_evaluation",
                    "physical_data_collected": True,
                    "sessions": ["session_001"],
                }
            ),
            encoding="utf-8",
        )
        dolu = bagimsiz_test_dogrula(kok)
        assert dolu["hatalar"] == []
        assert dolu["hazir"] is True


def test_eski_deneme_duruyor_ve_cevap_sizmiyor():
    assert (KOK / "test-seti" / "goruntuler").is_dir()
    assert (KOK / "test-seti" / "etiketler").is_dir()
    assert not (KOK / "test-seti" / "goruntuler" / "kare").exists()
    assert not (KOK / "test-seti" / "session_001").exists()
    assert not (KOK / "test-seti" / "manifest.json").exists()
    for yol in (KOK / "src" / "recovery").glob("*.py"):
        assert "expected.json" not in yol.read_text(encoding="utf-8")
    assert "expected.json" not in (KOK / "ui" / "app.js").read_text(encoding="utf-8")
    for ad in ("validate_dataset.py", "split_dataset.py"):
        metin = (KOK / "training" / "dataset" / ad).read_text(encoding="utf-8")
        assert "expected.json" not in metin


def main():
    test_sinif_kilidi_ve_etiket()
    test_oturum_ayrimi_deterministik()
    test_bagimsiz_oturum_ve_kronoloji()
    test_eski_deneme_duruyor_ve_cevap_sizmiyor()
    print("veri seti testleri gecti")


if __name__ == "__main__":
    main()
