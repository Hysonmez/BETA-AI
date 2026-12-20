"""Yeniden gözlem talebi. Hata kodu ve plan üretmez.

    py -3 tests/test_gozlem_talebi.py
"""

import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from vision.gozlem_talebi import TalepIz, talep


def _parca(kimlik, gorunur="VISIBLE", kutu=True, yuva=None):
    kayit = {
        "part_id": kimlik,
        "visibility": gorunur,
        "bbox": [1, 2, 40, 40] if kutu else None,
    }
    if yuva:
        kayit["yuva"] = yuva
    return kayit


def _gozlem(**degis):
    parcalar = [
        _parca("shaft_1"),
        _parca("bearing_1"),
        _parca("washer_1"),
        _parca("circlip_1"),
        _parca("cover_1"),
    ]
    for kimlik, kayit in degis.items():
        for indeks, parca in enumerate(parcalar):
            if parca["part_id"] == kimlik:
                parcalar[indeks] = kayit
    return {"session_id": "s1", "parts": parcalar}


def test_yeterli_kanitta_talep_yok():
    karar = {
        "parts": [
            {"part_id": "washer_1", "assembly_state": "FULL"},
            {"part_id": "circlip_1", "assembly_state": "FULL"},
        ],
        "findings": [],
    }
    assert talep(_gozlem(), karar) is None


def test_e01_talep_degildir():
    karar = {"parts": [], "findings": [{"error_code": "E01", "part_id": "washer_1"}]}
    belirsiz = _gozlem(washer_1=_parca("washer_1", "UNKNOWN", False))
    assert talep(belirsiz, karar) is None


def test_mesajlar_ayri_ve_kodsuz():
    yok = talep(_gozlem(
        shaft_1=_parca("shaft_1", "UNKNOWN", False),
        bearing_1=_parca("bearing_1", "UNKNOWN", False),
    ))
    assert yok["mesaj"] == "Montaj bölgesini yeniden gösteriniz."
    assert yok["hata_kodu"] is None and yok["plan"] is None
    yakin = talep(_gozlem(shaft_1=_parca("shaft_1", "UNKNOWN", False)))
    assert yakin["mesaj"] == "Kamerayı montaj yuvasına yaklaştırınız."
    ortu = talep(_gozlem(circlip_1=_parca("circlip_1", "OCCLUDED", False)))
    assert ortu["mesaj"] == "Kapak erişimini kontrol ediniz."
    segman = talep(_gozlem(circlip_1=_parca("circlip_1", "UNKNOWN", False)))
    assert segman["mesaj"] == "Segman kanalını görünür hale getiriniz."
    belirsiz = talep(_gozlem(washer_1=_parca("washer_1", "UNKNOWN", False)))
    assert belirsiz["mesaj"] == "Montaj bölgesini yeniden gösteriniz."
    assert belirsiz["tur"] == "gozlem_talebi"


def test_parlama_mesaji():
    import numpy as np

    parlak = np.full((20, 20, 3), 255, dtype=np.uint8)
    istek = talep(_gozlem(washer_1=_parca("washer_1", "UNKNOWN", False)), goruntu=parlak)
    assert istek["mesaj"] == "Işık yansımasını azaltınız."
    assert istek["hata_kodu"] is None


def test_ayni_mesaj_tekrar_sayilir():
    iz = TalepIz()
    ilk = iz.uygula(talep(_gozlem(washer_1=_parca("washer_1", "UNKNOWN", False))), "s1")
    ikinci = iz.uygula(talep(_gozlem(washer_1=_parca("washer_1", "UNKNOWN", False))), "s1")
    assert ilk["tekrar"] is False
    assert ikinci["tekrar"] is True
    assert ikinci["mesaj"] == ilk["mesaj"]
    iz.uygula(None, "s1")
    yeniden = iz.uygula(talep(_gozlem(washer_1=_parca("washer_1", "UNKNOWN", False))), "s1")
    assert yeniden["tekrar"] is False


if __name__ == "__main__":
    test_yeterli_kanitta_talep_yok()
    test_e01_talep_degildir()
    test_mesajlar_ayri_ve_kodsuz()
    test_parlama_mesaji()
    test_ayni_mesaj_tekrar_sayilir()
    print("ok")
