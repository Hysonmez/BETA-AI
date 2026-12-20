"""Dizi ve azimut kodunun donanımsız testleri.

Çalıştırma: `uv run --with pytest --with numpy python -m pytest training/test_dizi.py`
ya da pytest olmadan: `python3 training/test_dizi.py` (yalnızca numpy gerekir).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_KOK / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dizi import azimut_srp, gecikme_gcc, gecikmeler, mikrofon_konumlari  # noqa: E402
from dizi_benzet import kanallara_yay  # noqa: E402

SR = 16000


def _aci_hatasi(tahmin: float, gercek: float) -> float:
    return abs((tahmin - gercek + 180.0) % 360.0 - 180.0)


def test_gecikme_isareti_ve_alt_ornek():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(SR // 2)
    gecikme = 3.4 / SR
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(x.size, 1.0 / SR)
    y = np.fft.irfft(X * np.exp(-2j * np.pi * f * gecikme), x.size)
    tahmin, tepe = gecikme_gcc(x, y, SR)
    assert abs(tahmin - gecikme) < 0.15 / SR, (tahmin * SR, gecikme * SR)
    assert tepe > 0.5


def test_sifir_azimutta_on_mikrofonlar_erken():
    konumlar = mikrofon_konumlari()
    d = gecikmeler(0.0, konumlar)
    assert d.shape == (4,)
    assert d[0] > 0 and d[1] > 0 and d[2] < 0 and d[3] < 0
    assert np.isclose(d[0], d[1]) and np.isclose(d[2], d[3])


def test_tik_onde_gelme_yonu():
    x = np.zeros(4096)
    x[1000] = 1.0
    y = kanallara_yay(x, SR, 90.0, kazanc_sapmasi_db=0.0)  # 90° = sağ
    tepeler = [int(np.argmax(y[:, i])) for i in range(4)]
    assert tepeler[1] < tepeler[0], tepeler   # ön-sağ, ön-sol'den erken
    assert tepeler[3] < tepeler[2], tepeler   # arka-sağ, arka-sol'den erken


def test_azimut_taramasi_5_derece():
    rng = np.random.default_rng(11)
    x = rng.standard_normal(SR // 2)
    hatalar = []
    for gercek in range(0, 360, 15):
        y = kanallara_yay(x, SR, float(gercek), kazanc_sapmasi_db=0.0)
        tahmin, guven = azimut_srp(y, SR)
        hatalar.append(_aci_hatasi(tahmin, gercek))
        assert guven > 0.3, (gercek, tahmin, guven)
    assert max(hatalar) < 3.0, f"en büyük hata {max(hatalar):.2f}°"


def test_gurultulu_kayitta_cogunluk_dogru():
    rng = np.random.default_rng(19)
    x = rng.standard_normal(SR // 2)
    hatalar = []
    for gercek in range(0, 360, 30):
        y = kanallara_yay(
            x, SR, float(gercek), gurultu_db=0.0, kazanc_sapmasi_db=1.0,
            rng=np.random.default_rng(gercek),
        )
        tahmin, _ = azimut_srp(y, SR)
        hatalar.append(_aci_hatasi(tahmin, gercek))
    assert sum(h < 15.0 for h in hatalar) >= 10, hatalar


def test_iki_kanal_reddedilir():
    try:
        azimut_srp(np.zeros((100, 2)), SR)
    except ValueError:
        return
    raise AssertionError("iki kanalda hata vermeliydi")


TESTLER = (
    test_gecikme_isareti_ve_alt_ornek,
    test_sifir_azimutta_on_mikrofonlar_erken,
    test_tik_onde_gelme_yonu,
    test_azimut_taramasi_5_derece,
    test_gurultulu_kayitta_cogunluk_dogru,
    test_iki_kanal_reddedilir,
)

if __name__ == "__main__":
    for test in TESTLER:
        test()
        print(f"ok  {test.__name__}")
