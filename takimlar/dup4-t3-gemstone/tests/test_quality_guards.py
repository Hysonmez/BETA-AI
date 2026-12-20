"""Kalite denetimindeki dört düzeltmenin regresyonu.

    py -3 tests/test_quality_guards.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from core.pipeline import Hatti
from edge.init import ErisimHatasi, guvenli_yol
from edge.inference import _meta_oku, cikarim_iste
from ui_feed import anlik
from vision.yerel_olcum import yerel_ozet


def test_yerel_sure_o1_sayilmaz():
    ozet = yerel_ozet({"elapsed_fps": 12.5, "p95_ms": 40, "peak_process_mib": 80})
    assert ozet["o1_olcumu"] is False
    assert ozet["olcum_yeri"] == "yerel"
    assert ozet["elapsed_fps"] == 12.5
    kaynak = (KOK / "src" / "vision" / "runtime.py").read_text(encoding="utf-8")
    assert "yerel_ozet(" in kaynak
    assert "o1_olcumu" in kaynak
    assert "O1 olcumu degildir" in kaynak


def test_goreli_model_yolu_takim_kokundedir():
    with tempfile.TemporaryDirectory() as klasor:
        once = os.getcwd()
        os.chdir(klasor)
        try:
            hedef = guvenli_yol("model/pilot.onnx")
        finally:
            os.chdir(once)
    assert hedef == (KOK / "model" / "pilot.onnx").resolve()
    assert KOK.resolve() in hedef.parents


def test_goreli_yol_kokun_disina_cikamaz():
    try:
        guvenli_yol("../../olcum/kontrol.py")
    except ErisimHatasi as exc:
        assert exc.kod == "model_erisilemedi"
    else:
        raise AssertionError("kök dışı yol kabul edildi")


def test_mutlak_gecici_yol_cikarim_baslatmaz():
    with tempfile.TemporaryDirectory() as klasor:
        yol = Path(klasor) / "aday.onnx"
        yol.write_bytes(b"not-onnx")
        sonuc = cikarim_iste(str(yol), False)
    assert sonuc["durum"] == "NOT_TESTED"
    assert sonuc["cikarim_yapildi"] is False
    assert sonuc["neden"] == "kart_yok"


def test_bozuk_model_bilinen_hataya_donusur():
    with tempfile.TemporaryDirectory() as klasor:
        yol = Path(klasor) / "aday.onnx"
        yol.write_bytes(b"not-onnx")
        bilgi = _meta_oku(yol)
    assert bilgi["neden"] == "model_acilmadi"
    assert bilgi["durum"] == "ERISIM"
    kaynak = (KOK / "src" / "edge" / "inference.py").read_text(encoding="utf-8")
    assert "except Exception" not in kaynak


def test_temsil_kaydi_uretim_olmaz():
    with tempfile.TemporaryDirectory() as klasor:
        hat = Hatti("representative", {"role": "representative"}, klasor)
        hat._sakla({
            "gozlem": {"session_id": "oturum_a", "decision_point_id": "T01", "source": "camera"},
            "karar": {"session_id": "oturum_a"},
            "kurtarma": {"mesaj": None, "neden": None, "uygulandi": False},
            "dogrulama": {"mesaj": None, "neden": None, "uygulandi": False},
        })
        goruntu = anlik(klasor)
    assert goruntu["temsil"] is True
    assert goruntu["uretim"] is False
    assert goruntu["cikarim_yapildi"] is False
    assert goruntu["gozlem"]["source"] == "camera"
    ekran = (KOK / "ui" / "app.js").read_text(encoding="utf-8")
    assert "if (durum.temsil)" in ekran
    assert "Temsilî çalışma" in ekran


if __name__ == "__main__":
    test_yerel_sure_o1_sayilmaz()
    test_goreli_model_yolu_takim_kokundedir()
    test_goreli_yol_kokun_disina_cikamaz()
    test_mutlak_gecici_yol_cikarim_baslatmaz()
    test_bozuk_model_bilinen_hataya_donusur()
    test_temsil_kaydi_uretim_olmaz()
    print("kalite regresyonlari gecti")
