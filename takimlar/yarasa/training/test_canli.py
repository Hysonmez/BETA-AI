from __future__ import annotations

from collections import deque

from canli import _yumusat


def _olasilik(arka: float, drone: float, helikopter: float = 0.0,
              ucak: float = 0.0) -> dict:
    return {"arka-plan": arka, "drone": drone, "helikopter": helikopter, "ucak": ucak}


def _pencere(p: dict) -> dict:
    return {"sinif": "arka-plan", "guven": 0.0, "olasiliklar": dict(p),
            "azimut": None, "azimut_guven": None}


def test_tek_pencere_drone_bastirilir() -> None:
    gecmis: deque = deque()
    for _ in range(6):
        satir = _pencere(_olasilik(0.90, 0.08))
        _yumusat(satir, gecmis, 7, 4, 0.50)
    satir = _pencere(_olasilik(0.20, 0.70))
    _yumusat(satir, gecmis, 7, 4, 0.50)
    assert satir["sinif"] == "arka-plan"


def test_surekli_drone_gecer() -> None:
    gecmis: deque = deque()
    for _ in range(7):
        satir = _pencere(_olasilik(0.30, 0.65))
        _yumusat(satir, gecmis, 7, 4, 0.50)
    assert satir["sinif"] == "drone"
    assert satir["guven"] >= 0.50


def test_ilk_pencereler_arka_plan() -> None:
    gecmis: deque = deque()
    satir = _pencere(_olasilik(0.10, 0.85))
    _yumusat(satir, gecmis, 7, 4, 0.50)
    assert satir["sinif"] == "arka-plan"


def test_ucak_dusuk_guven_bastirilir() -> None:
    gecmis: deque = deque()
    for _ in range(7):
        satir = _pencere(_olasilik(0.36, 0.02, ucak=0.55))
        _yumusat(satir, gecmis, 7, 4, 0.50)
    assert satir["sinif"] == "arka-plan"


def test_ucak_yuksek_guven_gecer() -> None:
    gecmis: deque = deque()
    for _ in range(7):
        satir = _pencere(_olasilik(0.24, 0.02, ucak=0.70))
        _yumusat(satir, gecmis, 7, 4, 0.50)
    assert satir["sinif"] == "ucak"
