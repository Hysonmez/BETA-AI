"""Canlı operatör kaydı.

    py -3 tests/test_ui_live.py
"""

import json
import socket
import sys
import tempfile
import time
from pathlib import Path
from threading import Thread
from urllib.request import urlopen

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from app import ac
from core.init import UygulamaHatasi
from core.storage import yaz
from ui_feed import anlik
from ui_server import ac_sunucu, cek


def test_temsil_ve_eksik_recovery():
    with tempfile.TemporaryDirectory() as klasor:
        _ornek_yaz(klasor)
        goruntu = anlik(klasor, simdi=time.time(), eski_saniye=60)
        assert goruntu["temsil"] is True
        assert goruntu["cikarim_yapildi"] is False
        assert goruntu["tutarli"] is True
        assert goruntu["kurtarma"]["mesaj"]["status"] == "PLAN_FOUND"
        assert goruntu["kurtarma"]["uygulandi"] is False
        assert goruntu["dogrulama"]["mesaj"] is None
        assert goruntu["dogrulama"]["neden"] == "kanit_bekleniyor"
        assert goruntu["dogrulama"]["uygulandi"] is False
        _ornek_yaz(klasor, dugum_siniri=0)
        eksik = anlik(klasor, simdi=time.time(), eski_saniye=60)
        assert eksik["kurtarma"]["mesaj"] is None
        assert eksik["kurtarma"]["neden"] == "arama_siniri"
        assert eksik["kurtarma"]["uygulandi"] is False
        assert "expected.json" not in json.dumps(eksik)


def test_oturum_kronoloji_ve_kismi():
    with tempfile.TemporaryDirectory() as klasor:
        _ornek_yaz(klasor)
        kok = Path(klasor) / "session_001" / "T04"
        karar = json.loads((kok / "decision.json").read_text(encoding="utf-8"))
        karar["session_id"] = "session_002"
        (kok / "decision.json").write_text(json.dumps(karar), encoding="utf-8")
        farkli = anlik(klasor, simdi=time.time(), eski_saniye=60)
        assert farkli["tutarli"] is False
        assert farkli["uyari"] == "oturum_farkli"
        karar["session_id"] = "session_001"
        karar["timestamp_ms"] = 1000
        (kok / "decision.json").write_text(json.dumps(karar), encoding="utf-8")
        geri = anlik(klasor, simdi=time.time(), eski_saniye=60)
        assert geri["uyari"] == "kronoloji"
        (kok / "observation.json").write_text("{", encoding="utf-8")
        kismi = anlik(klasor)
        assert kismi["hata"] == "kismi_json"
        assert kismi["gozlem"] is None
        assert kismi["karar"] is None


def test_eski_ve_beklenen_gizli():
    with tempfile.TemporaryDirectory() as klasor:
        _ornek_yaz(klasor)
        kok = Path(klasor) / "session_001" / "T04"
        (kok / "expected.json").write_text(
            json.dumps({"role": "evaluation_only", "isaret": "YASAK_BEKLENEN"}),
            encoding="utf-8",
        )
        eski_an = time.time() - 3600
        for ad in ("observation.json", "decision.json", "recovery_durum.json", "verification_durum.json"):
            os_utime(kok / ad, eski_an)
        goruntu = anlik(klasor, simdi=time.time(), eski_saniye=15)
        metin = json.dumps(goruntu)
        assert goruntu["eski"] is True
        assert goruntu["temsil"] is True
        assert "YASAK_BEKLENEN" not in metin
        assert "evaluation_only" not in metin


def test_atomik_yazim():
    with tempfile.TemporaryDirectory() as klasor:
        hedef = yaz(klasor, "oturum_a", "T01", "observation.json", {"session_id": "oturum_a"})
        klasor_yol = hedef.parent
        assert hedef.is_file()
        assert not list(klasor_yol.glob("*.tmp"))
        assert json.loads(hedef.read_text(encoding="utf-8"))["session_id"] == "oturum_a"
        try:
            yaz(klasor, "oturum_a", "T01", "expected.json", {"role": "evaluation_only"})
        except UygulamaHatasi as exc:
            assert exc.kod == "gercek_cevap_sizintisi"
        else:
            raise AssertionError("expected.json yazıldı")


def test_otomatik_guncelleme_ve_kesinti():
    with tempfile.TemporaryDirectory() as klasor:
        _ornek_yaz(klasor)
        sunucu = ac_sunucu(klasor, 0)
        assert sunucu.server_address[0] == "127.0.0.1"
        isci = Thread(target=sunucu.serve_forever, daemon=True)
        isci.start()
        port = sunucu.server_address[1]
        try:
            ilk = cek(port)
            assert ilk["karar_noktasi"] == "T04"
            assert ilk["cikarim_yapildi"] is False
            _nokta_kopyala(klasor, "T05", 9000)
            ikinci = cek(port)
            assert ikinci["karar_noktasi"] == "T05"
            assert ikinci["zaman_ms"] == 9000
            assert "404" in _ham(port, "/expected.json")
            assert "404" in _ham(port, "/ui/../expected.json")
            assert "404" in _ham(port, "/test-seti/README.md")
            with urlopen("http://127.0.0.1:{0}/ui/index.html".format(port), timeout=2) as yanit:
                assert yanit.status == 200
        finally:
            sunucu.shutdown()
            sunucu.server_close()
        kopuk = cek(port)
        assert kopuk["bagli"] is False
        assert kopuk["uyari"] == "baglanti_kesildi"
        assert kopuk["cikarim_yapildi"] is False


def test_ekran_kaynagi():
    metin = (KOK / "ui" / "app.js").read_text(encoding="utf-8")
    assert "/api/durum" in metin
    assert "setInterval(canliCek, 2000)" in metin
    assert "Bağlantı kesildi" in metin
    assert "Eski kayıt" in metin
    assert "Uygulanmadı" in metin
    assert "dosya-gozlem" in metin
    assert "expected.json" not in metin
    assert "/docs/FIZIKSEL_DOGRULAMA_FORMU.json" in metin
    form = json.loads((KOK / "docs" / "FIZIKSEL_DOGRULAMA_FORMU.json").read_text(encoding="utf-8"))
    assert form["approved"] is False
    assert form["production_write_allowed"] is False
    recete = json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))
    assert recete["production_plan_allowed"] is False
    assert recete["verification"]["status"] == "UNVERIFIED"


def _ornek_yaz(klasor, dugum_siniri=None):
    recete = json.loads((KOK / "tests" / "fixtures" / "assembly_recipe_mock.json").read_text(encoding="utf-8"))
    gozlem = json.loads((KOK / "examples" / "observation.json").read_text(encoding="utf-8"))
    karar = json.loads((KOK / "examples" / "decision.json").read_text(encoding="utf-8"))
    hat = ac("representative", recete, klasor)
    return hat.isle(gozlem, karar, dugum_siniri=dugum_siniri)


def _nokta_kopyala(klasor, nokta, zaman):
    kaynak = Path(klasor) / "session_001" / "T04"
    hedef = Path(klasor) / "session_001" / nokta
    hedef.mkdir()
    for ad in ("observation.json", "decision.json", "recovery_durum.json", "verification_durum.json"):
        veri = json.loads((kaynak / ad).read_text(encoding="utf-8"))
        _zaman_yaz(veri, nokta, zaman)
        (hedef / ad).write_text(json.dumps(veri), encoding="utf-8")


def _zaman_yaz(veri, nokta, zaman):
    if isinstance(veri, dict):
        if "decision_point_id" in veri:
            veri["decision_point_id"] = nokta
        if "timestamp_ms" in veri:
            veri["timestamp_ms"] = zaman
        for deger in veri.values():
            _zaman_yaz(deger, nokta, zaman)
    elif isinstance(veri, list):
        for oge in veri:
            _zaman_yaz(oge, nokta, zaman)


def os_utime(yol, an):
    import os
    os.utime(yol, (an, an))


def _ham(port, yol):
    with socket.create_connection(("127.0.0.1", port), 2) as bag:
        bag.sendall("GET {0} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n".format(yol).encode("ascii"))
        return bag.recv(120).decode("latin1")


if __name__ == "__main__":
    test_temsil_ve_eksik_recovery()
    test_oturum_kronoloji_ve_kismi()
    test_eski_ve_beklenen_gizli()
    test_atomik_yazim()
    test_otomatik_guncelleme_ve_kesinti()
    test_ekran_kaynagi()
    print("canli arayuz testleri gecti")
