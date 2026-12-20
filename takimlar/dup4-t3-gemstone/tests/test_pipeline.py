"""Uygulama akışı. Sahte gerçek mesaj üretilmez.

    py -3 tests/test_pipeline.py
"""

import copy
import json
import sys
import tempfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from app import ac
from core.init import UygulamaHatasi
from core.storage import yaz


def _yukle(yol):
    return json.loads(Path(yol).read_text(encoding="utf-8"))


def _ornek():
    gozlem = _yukle(KOK / "examples" / "observation.json")
    karar = _yukle(KOK / "examples" / "decision.json")
    recete = _yukle(KOK / "tests" / "fixtures" / "assembly_recipe_mock.json")
    return gozlem, karar, recete


def test_temsil_akisi():
    gozlem, karar, recete = _ornek()
    with tempfile.TemporaryDirectory() as klasor:
        hat = ac("representative", recete, klasor)
        kayit = hat.isle(gozlem, karar)
        assert kayit["durdu"] is False
        assert kayit["temsil"] is True
        assert kayit["cikarim_yapildi"] is False
        assert kayit["kurtarma"]["mesaj"]["status"] == "PLAN_FOUND"
        assert kayit["kurtarma"]["uygulandi"] is False
        assert kayit["dogrulama"]["neden"] == "kanit_bekleniyor"
        assert kayit["dogrulama"]["mesaj"] is None
        kok = Path(klasor) / "session_001" / "T04"
        assert (kok / "observation.json").is_file()
        assert not (kok / "expected.json").exists()


def test_gercek_mod_durur():
    _, _, recete = _ornek()
    uretim = _yukle(KOK / "configs" / "assembly_recipe.json")
    with tempfile.TemporaryDirectory() as klasor:
        hat = ac("production", uretim, klasor)
        kayit = hat.isle(None, None)
        assert kayit["durdu"] is True
        assert kayit["gozlem"] is None
        assert kayit["karar"] is None
        assert "recete_dogrulanmadi" in kayit["nedenler"]
        assert "gorsel_modul_yok" in kayit["nedenler"]
        assert "karar_motoru_yok" in kayit["nedenler"]
        assert "model_yok" not in kayit["nedenler"]
        assert "kamera_yok" in kayit["nedenler"]
        assert kayit["o1"]["cikarim_yapildi"] is False
        assert list(Path(klasor).rglob("*.json")) == []
        hat_recete = ac("representative", recete, klasor)
        assert "recete_uygunsuz" not in hat_recete.isle(*_ornek()[:2])["nedenler"]
        dur = ac("representative", uretim, klasor).isle(*_ornek()[:2])
        assert dur["durdu"] is True
        assert dur["nedenler"] == ["recete_uygunsuz"]
        assert dur["gozlem"] is None


def test_gecersiz_mesaj():
    gozlem, karar, recete = _ornek()
    bozuk = copy.deepcopy(gozlem)
    del bozuk["session_id"]
    with tempfile.TemporaryDirectory() as klasor:
        hat = ac("representative", recete, klasor)
        try:
            hat.isle(bozuk, karar)
        except UygulamaHatasi as exc:
            assert exc.kod == "mesaj_gecersiz"
        else:
            raise AssertionError("geçersiz mesaj kabul edildi")


def test_oturum_ve_kronoloji():
    gozlem, karar, recete = _ornek()
    with tempfile.TemporaryDirectory() as klasor:
        hat = ac("representative", recete, klasor)
        hat.isle(gozlem, karar)
        baska = copy.deepcopy(gozlem)
        baska["session_id"] = "session_002"
        baska["timestamp_ms"] = 5000
        baska["decision_point_id"] = "T05"
        try:
            hat.oturum.ekle(baska, "observation")
        except UygulamaHatasi as exc:
            assert exc.kod == "oturum_farkli"
        else:
            raise AssertionError("farklı oturum kabul edildi")
        eski = copy.deepcopy(gozlem)
        eski["timestamp_ms"] = 1000
        eski["decision_point_id"] = "T03"
        try:
            hat.oturum.ekle(eski, "observation")
        except UygulamaHatasi as exc:
            assert exc.kod == "kronoloji"
        else:
            raise AssertionError("eski zaman kabul edildi")


def test_recovery_yokken_neden_kalir():
    gozlem, karar, recete = _ornek()
    with tempfile.TemporaryDirectory() as klasor:
        hat = ac("representative", recete, klasor)
        kayit = hat.isle(gozlem, karar, dugum_siniri=0)
        assert kayit["kurtarma"]["mesaj"] is None
        assert kayit["kurtarma"]["neden"] == "arama_siniri"
        assert kayit["kurtarma"]["cozum_yok"] is False
        assert kayit["kurtarma"]["uygulandi"] is False


def test_beklenen_sizinti():
    with tempfile.TemporaryDirectory() as klasor:
        try:
            yaz(klasor, "oturum_a", "T01", "expected.json", {"role": "evaluation_only"})
        except UygulamaHatasi as exc:
            assert exc.kod == "gercek_cevap_sizintisi"
        else:
            raise AssertionError("expected.json yazıldı")


def main():
    test_temsil_akisi()
    test_gercek_mod_durur()
    test_gecersiz_mesaj()
    test_oturum_ve_kronoloji()
    test_recovery_yokken_neden_kalir()
    test_beklenen_sizinti()
    print("uygulama hatti testleri gecti")


if __name__ == "__main__":
    main()
