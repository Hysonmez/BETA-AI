"""Kenar yazılım kapıları. Kart başarısı ve metrik yazılmaz.

    py -3 tests/test_edge.py
"""

import json
import sys
import tempfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from edge.calibration import kalibrasyon_durumu
from edge.camera import akis_ac
from edge.environment import ortam_durumu
from edge.healthcheck import denetle
from edge.inference import cikarim_iste, giris_beyani, model_denetimi
from edge.init import ErisimHatasi, ayar_yukle, sistemi_hazirla


def _tam_kok(klasor):
    klasor = Path(klasor)
    (klasor / "opt").mkdir()
    (klasor / "opt" / "t3-edgeai-env").write_text("SDK: 11_00_00\n", encoding="utf-8")
    (klasor / "boot").mkdir()
    (klasor / "boot" / "uEnv.txt").write_text(
        "overlays=k3-am67a-t3-gem-o1-edgeai-apps.dtbo\n",
        encoding="utf-8",
    )
    (klasor / "etc").mkdir()
    (klasor / "etc" / "os-release").write_text(
        'NAME="Ubuntu"\nVERSION_ID="22.04"\n',
        encoding="utf-8",
    )


def _kopya():
    ayar = ayar_yukle()
    return json.loads(json.dumps(ayar))


def test_bu_makine_cikarim_yazmaz():
    sonuc = sistemi_hazirla()
    assert sonuc["o1_iz"]["o1_uzerinde"] is False
    assert sonuc["o1_iz"]["tidl_dogrulandi"] is False
    assert sonuc["o1_iz"]["metrik"] is None
    assert sonuc["giris_beyani"]["beyan_320"] is True
    assert sonuc["model"]["durum"] == "OKUNDU"
    assert sonuc["model"]["giris_320"] is True
    assert sonuc["model"]["cikarim_yapildi"] is False
    assert sonuc["kamera"]["durum"] == "NOT_TESTED"
    assert sonuc["kamera"]["gstreamer_acildi"] is False
    assert sonuc["kamera"]["kare"] is None
    assert sonuc["kamera"]["boru"] is None
    assert sonuc["kalibrasyon"]["durum"] == "NOT_TESTED"
    assert sonuc["kalibrasyon"]["olculdu"] is False
    assert sonuc["kalibrasyon"]["matris"] is None
    assert sonuc["ortam"]["hizlandirma"] == "NOT_TESTED"
    assert sonuc["tidl_hizlandirma"] == "NOT_TESTED"
    assert sonuc["cikarim_yapildi"] is False
    assert sonuc["metrik"] is None
    assert "fps" not in sonuc


def test_tidl_adi_hizlandirma_degildir():
    def oku():
        return {
            "surum": "denetim",
            "saglayicilar": ["TIDLExecutionProvider", "CPUExecutionProvider"],
        }

    ortam = ortam_durumu(oku)
    assert ortam["onnxruntime"] == "VAR"
    assert ortam["tidl_listelendi"] is True
    assert ortam["hizlandirma"] == "NOT_TESTED"


def test_onnxruntime_yoksa_liste_yok():
    def oku():
        raise ErisimHatasi("onnxruntime_yok")

    ortam = ortam_durumu(oku)
    assert ortam["onnxruntime"] == "YOK"
    assert ortam["saglayicilar"] is None
    assert ortam["tidl_listelendi"] is False
    assert ortam["hizlandirma"] == "NOT_TESTED"


def test_dosya_izi_kart_sayilmaz():
    with tempfile.TemporaryDirectory() as klasor:
        _tam_kok(klasor)
        sonuc = denetle(klasor, _kopya())
    assert sonuc["o1_iz"]["canli_kok"] is False
    assert sonuc["o1_iz"]["o1_uzerinde"] is False
    assert sonuc["o1_iz"]["izler"]["edgeai_overlay"] is True
    assert sonuc["o1_iz"]["tidl_dogrulandi"] is False
    assert "tidl_saglayici_calistirilmadi" in sonuc["o1_iz"]["eksikler"]


def test_giris_beyani():
    ayar = _kopya()
    assert giris_beyani(ayar)["beyan_320"] is True
    ayar["input"]["width"] = 640
    assert giris_beyani(ayar)["beyan_320"] is False
    ayar["input"]["width"] = True
    try:
        giris_beyani(ayar)
    except ErisimHatasi as exc:
        assert exc.kod == "giris_beyani_gecersiz"
    else:
        raise AssertionError("bool giriş kabul edildi")


def test_model_yok_ve_meta_cikarim_degil():
    ayar = _kopya()
    ayar["model"]["path"] = None
    assert model_denetimi(ayar)["durum"] == "MODEL_YOK"
    okunan = model_denetimi(_kopya())
    assert okunan["durum"] == "OKUNDU"
    assert okunan["giris_320"] is True
    assert okunan["cikarim_yapildi"] is False
    with tempfile.TemporaryDirectory() as klasor:
        yol = Path(klasor) / "aday.onnx"
        yol.write_bytes(b"")
        ayar["model"]["path"] = str(yol)

        def oku(dosya):
            assert dosya == yol
            return {
                "durum": "OKUNDU",
                "girdiler": [{"ad": "images", "sekil": [1, 3, 320, 320]}],
                "ciktilar": [{"ad": "output0", "sekil": [1, 5]}],
                "giris_320": True,
                "neden": None,
            }

        bilgi = model_denetimi(ayar, oku)
    assert bilgi["giris_320"] is True
    assert bilgi["cikarim_yapildi"] is False
    assert bilgi["girdiler"][0]["sekil"][2:] == [320, 320]


def test_yanlis_giris_cikarim_acmaz():
    with tempfile.TemporaryDirectory() as klasor:
        yol = Path(klasor) / "aday.onnx"
        yol.write_bytes(b"")
        ayar = _kopya()
        ayar["model"]["path"] = str(yol)

        def oku(dosya):
            del dosya
            return {
                "durum": "OKUNDU",
                "girdiler": [{"ad": "images", "sekil": [1, 3, 640, 640]}],
                "ciktilar": [{"ad": "output0", "sekil": [1, 5]}],
                "giris_320": False,
                "neden": None,
            }

        bilgi = model_denetimi(ayar, oku)
    assert bilgi["giris_320"] is False
    assert bilgi["cikarim_yapildi"] is False


def test_cevrimdisi_cikarim_calismaz():
    try:
        cikarim_iste(None, False)
    except ErisimHatasi as exc:
        assert exc.kod == "model_yok"
    else:
        raise AssertionError("eksik model kabul edildi")
    with tempfile.TemporaryDirectory() as klasor:
        yol = Path(klasor) / "aday.onnx"
        yol.write_bytes(b"")
        for kart in (False, True):
            sonuc = cikarim_iste(yol, kart)
            assert sonuc["durum"] == "NOT_TESTED"
            assert sonuc["cikarim_yapildi"] is False
            assert sonuc["cikti"] is None


def test_kalibrasyon_sayisi_tasinmaz():
    ayar = _kopya()
    bos = kalibrasyon_durumu(ayar)
    assert bos["olculdu"] is False
    assert bos["piksel_mm"] is None
    assert bos["beyan_yoksayildi"] is False
    ayar["calibration"] = {
        "measured": True,
        "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "distortion": [0.1],
        "pixels_per_mm": 4.2,
    }
    dolu = kalibrasyon_durumu(ayar)
    assert dolu["durum"] == "NOT_TESTED"
    assert dolu["olculdu"] is False
    assert dolu["matris"] is None
    assert dolu["bozulma"] is None
    assert dolu["piksel_mm"] is None
    assert dolu["beyan_yoksayildi"] is True


def test_kamera_acilmaz():
    try:
        akis_ac(_kopya())
    except ErisimHatasi as exc:
        assert exc.kod == "kamera_acilmadi"
    else:
        raise AssertionError("kamera akışı açıldı")


def test_ayar_erisim_hatalari():
    with tempfile.TemporaryDirectory() as klasor:
        try:
            ayar_yukle(Path(klasor) / "yok.json")
        except ErisimHatasi as exc:
            assert exc.kod == "ayar_yok"
        else:
            raise AssertionError("olmayan ayar kabul edildi")
        bozuk = Path(klasor) / "bozuk.json"
        bozuk.write_text("{", encoding="utf-8")
        try:
            ayar_yukle(bozuk)
        except ErisimHatasi as exc:
            assert exc.kod == "ayar_okunamadi"
        else:
            raise AssertionError("bozuk ayar kabul edildi")
        eksik = Path(klasor) / "eksik.json"
        eksik.write_text("{}", encoding="utf-8")
        try:
            ayar_yukle(eksik)
        except ErisimHatasi as exc:
            assert exc.kod == "ayar_eksik"
        else:
            raise AssertionError("eksik ayar kabul edildi")


def test_oturum_cagrisi_yok():
    for ad in ("inference.py", "environment.py", "camera.py", "healthcheck.py"):
        metin = (KOK / "src" / "edge" / ad).read_text(encoding="utf-8")
        assert ".run(" not in metin
        assert "fps" not in metin.lower()


def main():
    test_bu_makine_cikarim_yazmaz()
    test_tidl_adi_hizlandirma_degildir()
    test_onnxruntime_yoksa_liste_yok()
    test_dosya_izi_kart_sayilmaz()
    test_giris_beyani()
    test_model_yok_ve_meta_cikarim_degil()
    test_yanlis_giris_cikarim_acmaz()
    test_cevrimdisi_cikarim_calismaz()
    test_kalibrasyon_sayisi_tasinmaz()
    test_kamera_acilmaz()
    test_ayar_erisim_hatalari()
    test_oturum_cagrisi_yok()
    print("kenar altyapi testleri gecti")


if __name__ == "__main__":
    main()
