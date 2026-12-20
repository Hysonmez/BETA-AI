"""Kamera listesi ilk eksik indekste kesilmez.

    py -3 tests/test_kamera_liste.py
"""

import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

import vision.canli as canli


def test_liste_tum_indeksleri_tarar():
    eski = canli.kamera_durumu

    def sahte(indeks):
        return {"bagli": indeks == 2}

    canli.kamera_durumu = sahte
    try:
        kameralar = canli.CanliKamera().liste()
    finally:
        canli.kamera_durumu = eski
    assert [kayit["indeks"] for kayit in kameralar] == [0, 1, 2, 3]
    assert kameralar[2]["bagli"] is True
    assert kameralar[0]["bagli"] is False


if __name__ == "__main__":
    test_liste_tum_indeksleri_tarar()
    print("ok")
