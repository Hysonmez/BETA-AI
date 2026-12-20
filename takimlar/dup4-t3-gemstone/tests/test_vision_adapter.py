"""Görüntü çıktısının Observation uyarlaması.

    py -3 tests/test_vision_adapter.py
"""

import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from core.init import UygulamaHatasi
from core.pipeline import GorselBaglanti
from vision.adapter import GIRIS_BOYUTU, SINIFLAR, kutuyu_cevir, model_kapisi, uyarla
from vision.events import read_events


class _Modul:
    def gozlem(self, cerceve):
        return cerceve["satirlar"]


def test_sema_ve_kutu():
    assert SINIFLAR == ("shaft", "bearing", "washer", "circlip", "cover")
    assert GIRIS_BOYUTU == (320, 320)
    assert kutuyu_cevir([10, 20, 30, 50]) == [10, 20, 20, 30]
    mesaj = uyarla(
        [_satir("S1", [10, 20, 30, 50], 0.9, "VISIBLE", None), _satir("B1", [1, 2, 11, 12], 0.8, "VISIBLE", None)],
        decision_point_id="T04",
        source="representative",
        image={"width": 1280, "height": 720},
    )
    assert mesaj["schema_version"] == "1.3.0"
    assert mesaj["frame_id"] == "4"
    assert mesaj["decision_point_id"] == "T04"
    assert mesaj["source"] == "representative"
    mil = _bul(mesaj, "shaft_1")
    assert mil["class_id"] == 0
    assert mil["bbox"] == [10, 20, 20, 30]
    assert mil["gap_mm"] is None
    rulman = _bul(mesaj, "bearing_1")
    assert rulman["gap_mm"] is None
    assert rulman["visibility"] == "VISIBLE"
    pul = _bul(mesaj, "washer_1")
    assert pul["bbox"] is None
    assert pul["visibility"] == "UNKNOWN"
    assert "assembly_state" not in pul
    assert pul["evidence_id"] != _bul(mesaj, "circlip_1")["evidence_id"]


def test_tekrar_ve_bosluk():
    tekrar = uyarla(
        [
            _satir("W1", [0, 0, 4, 4], 0.9, "VISIBLE", None),
            _satir("W1", [5, 5, 9, 9], 0.7, "VISIBLE", None),
        ],
        decision_point_id="T05",
        source="representative",
        image={"width": 100, "height": 100},
    )
    pul = _bul(tekrar, "washer_1")
    assert pul["bbox"] is None
    assert pul["visibility"] == "UNKNOWN"
    olculu = uyarla(
        [_satir("B1", [1, 1, 5, 5], 0.9, "VISIBLE", 1.2)],
        decision_point_id="T06",
        source="representative",
        image={"width": 100, "height": 100},
        kalibrasyon={"validated": True, "mm_per_px": 0.05},
    )
    assert _bul(olculu, "bearing_1")["gap_mm"] == 1.2
    try:
        uyarla(
            [_satir("S1", [1, 1, 3, 3], 0.9, "VISIBLE", None, zaman=10), _satir("B1", [1, 1, 3, 3], 0.9, "VISIBLE", None, zaman=5)],
            decision_point_id="T07",
            source="representative",
            image={"width": 100, "height": 100},
        )
    except UygulamaHatasi as exc:
        assert exc.kod == "gozlem_uyumsuz"
    else:
        raise AssertionError("zaman çakışması geçti")


def test_model_kutu_kalibrasyon_sema():
    try:
        model_kapisi(str(KOK / "model" / "pilot.onnx"))
    except UygulamaHatasi as exc:
        assert exc.kod == "model_yok"
    else:
        raise AssertionError("eksik model geçti")
    try:
        GorselBaglanti(_Modul()).gozlem({
            "model": str(KOK / "model" / "yok.onnx"),
            "satirlar": [_satir("S1", [1, 1, 4, 4], 0.9, "VISIBLE", None)],
            "decision_point_id": "T09",
            "source": "representative",
            "image": {"width": 320, "height": 320},
        })
    except UygulamaHatasi as exc:
        assert exc.kod == "model_yok"
    else:
        raise AssertionError("eksik model gözlem üretti")
    for kutu in ([10, 10, 10, 20], [8, 4, 3, 9], [-1, 0, 4, 4], [1, 2, 3], None):
        mesaj = uyarla(
            [_satir("S1", kutu, 0.9, "VISIBLE", None)],
            decision_point_id="T10",
            source="representative",
            image={"width": 320, "height": 320},
        )
        mil = _bul(mesaj, "shaft_1")
        assert mil["bbox"] is None
        assert mil["visibility"] == "UNKNOWN"
        assert "assembly_state" not in mil
    kalibrasyonsuz = uyarla(
        [_satir("B1", [1, 1, 8, 8], 0.9, "VISIBLE", 1.2)],
        decision_point_id="T11",
        source="representative",
        image={"width": 320, "height": 320},
        kalibrasyon=None,
    )
    assert _bul(kalibrasyonsuz, "bearing_1")["gap_mm"] is None
    dogrulanmamis = uyarla(
        [_satir("B1", [1, 1, 8, 8], 0.9, "VISIBLE", 1.2)],
        decision_point_id="T12",
        source="representative",
        image={"width": 320, "height": 320},
        kalibrasyon={"validated": False, "mm_per_px": 0.05},
    )
    assert _bul(dogrulanmamis, "bearing_1")["gap_mm"] is None
    ayar = __import__("json").loads((KOK / "configs" / "vision.json").read_text(encoding="utf-8"))
    assert ayar["calibration"] is None
    assert ayar["size"] == [320, 320]
    from core.contracts import mesaj_dogrula
    from core.pipeline import KararBaglanti

    gecerli = mesaj_dogrula("observation", kalibrasyonsuz)
    assert gecerli["schema_version"] == "1.3.0"
    assert len(gecerli["parts"]) == 5
    assert [parca["class_id"] for parca in gecerli["parts"]] == [0, 1, 2, 3, 4]
    try:
        KararBaglanti().karar(gecerli)
    except UygulamaHatasi as exc:
        assert exc.kod == "karar_motoru_yok"
    else:
        raise AssertionError("karar motoru bağlandı")
    juri = (KOK / "requirements.txt").read_text(encoding="utf-8")
    assert "numpy==" in juri
    assert "opencv-python-headless==" in juri
    assert "jsonschema==" in juri
    assert "onnxruntime==" in juri
    assert 'platform_machine != "aarch64"' in juri
    gelistirme = (KOK / "requirements-vision.txt").read_text(encoding="utf-8")
    assert "numpy>=1.24,<3" in gelistirme
    assert "onnxruntime>=1.16" in gelistirme
    assert "O1" in gelistirme


def test_bilinmeyen_kanit_kareyi_korur():
    """UNKNOWN satırın kanıt kimliği düşmez. Kutu yokluğu eksiklik yazılmaz."""
    ilk = uyarla(
        [_satir("C1", None, 0.0, "UNKNOWN", None)],
        decision_point_id="T04",
        source="representative",
        image={"width": 320, "height": 320},
        frame_id=4,
    )
    segman = _bul(ilk, "circlip_1")
    assert segman["visibility"] == "UNKNOWN"
    assert segman["bbox"] is None
    assert segman["evidence_id"] == "ev-C1"
    assert "assembly_state" not in segman

    ikinci_satir = _satir("C1", None, 0.0, "UNKNOWN", None)
    ikinci_satir["frame_id"] = 5
    ikinci_satir["evidence_id"] = "session_001-5-C1"
    ikinci = uyarla(
        [ikinci_satir],
        decision_point_id="T05",
        source="representative",
        image={"width": 320, "height": 320},
        frame_id=5,
    )
    sonraki = _bul(ikinci, "circlip_1")
    assert sonraki["evidence_id"] == "session_001-5-C1"
    assert sonraki["evidence_id"] != segman["evidence_id"]
    assert sonraki["visibility"] == "UNKNOWN"

    kimliksiz = _satir("C1", None, 0.0, "OCCLUDED", None)
    kimliksiz["evidence_id"] = ""
    kimliksiz["frame_id"] = 6
    ucuncu = uyarla(
        [kimliksiz],
        decision_point_id="T06",
        source="representative",
        image={"width": 320, "height": 320},
        frame_id=6,
    )
    ortulu = _bul(ucuncu, "circlip_1")
    assert ortulu["visibility"] == "OCCLUDED"
    assert ortulu["evidence_id"] == "ev_session_001_circlip_1_6"
    assert ortulu["bbox"] is None


def test_baglanti_ve_olay():
    try:
        GorselBaglanti().gozlem(None)
    except UygulamaHatasi as exc:
        assert exc.kod == "gorsel_modul_yok"
    else:
        raise AssertionError("modül yokken gözlem üretildi")
    mesaj = GorselBaglanti(_Modul()).gozlem({
        "satirlar": [_satir("K1", [2, 2, 6, 8], 0.6, "VISIBLE", None)],
        "decision_point_id": "T08",
        "source": "representative",
        "image": {"width": 320, "height": 320},
    })
    assert _bul(mesaj, "cover_1")["class_id"] == 4
    assert _bul(mesaj, "cover_1")["bbox"] == [2, 2, 4, 6]
    assert read_events(None, {"S1": {}}) == {}


def _satir(yuva, kutu, guven, gorunur, bosluk, zaman=4000):
    return {
        "session_id": "session_001",
        "part_id": yuva,
        "frame_id": 4,
        "timestamp_ms": zaman,
        "bbox": kutu,
        "confidence": guven,
        "visibility": gorunur,
        "gap_mm": bosluk,
        "evidence_id": "ev-" + yuva,
        "event_type": "OBSERVE",
    }


def _bul(mesaj, kimlik):
    for parca in mesaj["parts"]:
        if parca["part_id"] == kimlik:
            return parca
    raise AssertionError(kimlik)


if __name__ == "__main__":
    test_sema_ve_kutu()
    test_tekrar_ve_bosluk()
    test_model_kutu_kalibrasyon_sema()
    test_bilinmeyen_kanit_kareyi_korur()
    test_baglanti_ve_olay()
    print("goruntu uyarlama testleri gecti")
