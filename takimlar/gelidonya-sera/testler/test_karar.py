import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import karar
from sensorler import _crc8


def test_isitici_histerezis():
    k = karar.IsiticiDurumu()
    k = karar.isitici_karari(k, 0.5, 1.0, 2.0, 45, False, True); assert k.acik
    k = karar.isitici_karari(k, 2.5, 1.0, 2.0, 45, False, True); assert k.acik        # 3 °C'ye kadar açık
    k = karar.isitici_karari(k, 3.1, 1.0, 2.0, 45, False, True); assert not k.acik
    k = karar.isitici_karari(k, 2.5, 1.0, 2.0, 45, False, True); assert not k.acik    # kapalıyken 2.5'ta açılmaz


def test_guvenlik():
    a = karar.IsiticiDurumu(True)
    assert not karar.isitici_karari(a, None, 1.0, 2.0, 45, False, True).acik
    assert not karar.isitici_karari(a, 46, 50.0, 2.0, 45, False, True).acik
    assert not karar.isitici_karari(a, 0.0, 1.0, 2.0, 45, True, True).acik
    assert not karar.isitici_karari(a, 0.0, 1.0, 2.0, 45, False, False).acik


def test_sht4x_crc():
    assert _crc8(bytes([0xBE, 0xEF])) == 0x92   # Sensirion veri sayfasındaki örnek


def test_tahmin_soguma():
    t = karar.Tahminci()
    assert t.hazir()
    z = pd.date_range("2026-01-10 00:00", periods=40, freq="h")
    sic = 10 + 6 * np.cos(2 * np.pi * (z.hour - 14) / 24)
    sic = sic - np.linspace(0, 16, len(z))         # her gece belirgin daha soğuk
    sonuc = t.tahmin(z, sic, don_esik_c=0.0, temkin=0.0, takip_payi=1.0)
    assert sonuc.seviye in ("onlem", "takip"), sonuc
    sicak = t.tahmin(z, sic + 15, don_esik_c=0.0, temkin=0.0, takip_payi=1.0)
    assert sicak.seviye == "yok", sicak


def test_veri_yetersiz():
    t = karar.Tahminci()
    z = pd.date_range("2026-01-10", periods=5, freq="h")
    assert t.tahmin(z, [5] * 5, 0, 0, 1).seviye == "veri_bekleniyor"
