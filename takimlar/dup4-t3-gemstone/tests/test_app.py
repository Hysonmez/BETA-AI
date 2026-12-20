"""Uygulama girişi ve entegrasyon noktaları.

    py -3 tests/test_app.py
"""

import json
import sys
import tempfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from app import GorselBaglanti, KararBaglanti, ac
from core.init import UygulamaHatasi


def test_baglanti_algoritma_yazmaz():
    try:
        GorselBaglanti().gozlem(None)
    except UygulamaHatasi as exc:
        assert exc.kod == "gorsel_modul_yok"
    else:
        raise AssertionError("görüntü modülü varmış gibi çalıştı")
    try:
        KararBaglanti().karar(None)
    except UygulamaHatasi as exc:
        assert exc.kod == "karar_motoru_yok"
    else:
        raise AssertionError("karar motoru varmış gibi çalıştı")


def test_giris_temsil_kaydi():
    recete = json.loads((KOK / "tests" / "fixtures" / "assembly_recipe_mock.json").read_text(encoding="utf-8"))
    gozlem = json.loads((KOK / "examples" / "observation.json").read_text(encoding="utf-8"))
    karar = json.loads((KOK / "examples" / "decision.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as klasor:
        hat = ac("representative", recete, klasor)
        kayit = hat.isle(gozlem, karar)
    assert kayit["kurtarma"]["uygulandi"] is False
    assert kayit["cikarim_yapildi"] is False


def main():
    test_baglanti_algoritma_yazmaz()
    test_giris_temsil_kaydi()
    print("uygulama giris testleri gecti")


if __name__ == "__main__":
    main()
