"""Energy gate of the live app (src/canli.py, also used by src/canli_ekran.py); the jury path is not gated."""
import numpy as np
import pytest

import canli
from yumusatma import Alarm

PENCERE = 15360   # 0.96 s at 16 kHz


def sinus(dbfs: float) -> np.ndarray:
    """1 kHz sine whose RMS is exactly `dbfs`."""
    t = np.arange(PENCERE) / 16000.0
    return (np.sqrt(2) * 10 ** (dbfs / 20) * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)


class SahteModel:
    """Always 'drone' (p=0.99); counts how often it is called."""
    def __init__(self, p: float = 0.99):
        self.p, self.cagri = p, 0

    def __call__(self, w):
        self.cagri += 1
        return self.p


def akis(seviye_db: float, esik: float, adim: int = 12):
    model, alarm = SahteModel(), Alarm(0.617, 0.37, 3, 4, 4)
    durumlar = []
    for _ in range(adim):
        p, _, _ = canli.pencere_karari(sinus(seviye_db), esik, model)
        durumlar.append(alarm.guncelle(p))
    return durumlar, model.cagri


def test_seviye_dbfs():
    assert canli.seviye_dbfs(sinus(-30)) == pytest.approx(-30, abs=0.05)
    assert canli.seviye_dbfs(np.zeros(PENCERE, np.float32)) == pytest.approx(-200, abs=0.01)


def test_esik_altinda_alarm_yok_model_cagrilmaz():
    durumlar, cagri = akis(-70, -60)            # quiet room far below the gate, model would say drone
    assert not any(durumlar) and cagri == 0
    p, seviye, kapili = canli.pencere_karari(sinus(-70), -60, SahteModel())
    assert (p, kapili) == (0.0, True) and seviye == pytest.approx(-70, abs=0.05)


def test_normal_seviyede_davranis_degismez():
    acik, cagri = akis(-30, -60)                 # normal level: gate open
    kapali, _ = akis(-30, -200)                  # gate disabled
    assert acik == kapali and cagri == 12
    assert acik[:2] == [False, False] and all(acik[2:])   # 3-of-4 rule fires on the 3rd window as before
    p, _, kapili = canli.pencere_karari(sinus(-30), -60, SahteModel(0.42))
    assert (p, kapili) == (0.42, False)


def test_kapi_kapatilabilir():
    durumlar, cagri = akis(-70, -200)            # -200 disables the gate: model decides even when very quiet
    assert any(durumlar) and cagri == 12
    p, _, kapili = canli.pencere_karari(np.zeros(PENCERE, np.float32), -200, SahteModel(0.5))
    assert (p, kapili) == (0.5, False)
