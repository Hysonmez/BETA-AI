import numpy as np
import pytest

import metrikler as m
from yumusatma import Alarm, alarm_bolumleri, olay_degerlendir


def test_karisiklik_ve_f1():
    y = np.array([1, 1, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.0])
    r = m.ozet_metrikler(y, p, 0.5)
    assert (r["tp"], r["fp"], r["tn"], r["fn"]) == (2, 1, 2, 1)
    assert r["f1"] == pytest.approx(2 / 3)
    assert r["dengeli_dogruluk"] == pytest.approx(2 / 3)


def test_auc_bilinen_degerler():
    y = np.array([0, 0, 1, 1])
    assert m.roc_auc(y, np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx(0.75)
    assert m.pr_auc(y, np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx(0.8333333, abs=1e-6)
    assert m.roc_auc(np.ones(3), np.array([0.1, 0.2, 0.3])) == 0.0   # one class -> 0.0 (JSON-safe)


def test_auc_sklearn_ile_ayni():
    skm = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.random(300), 2)   # with ties
    assert m.roc_auc(y, s) == pytest.approx(skm.roc_auc_score(y, s))
    assert m.pr_auc(y, s) == pytest.approx(skm.average_precision_score(y, s))


def test_fa_butcesi():
    y = np.array([0] * 100 + [1] * 10)
    s = np.r_[np.linspace(0, 0.99, 100), np.ones(10)]
    t = m.fa_butcesi_esigi(y, s, 0.05)
    fpr = np.mean(s[:100] >= t)
    assert fpr <= 0.05 and np.mean(s[:100] >= np.nextafter(t, 0) - 0.011) > 0.05


def test_softmax_kosinus():
    assert np.allclose(m.softmax(np.array([0.0, 0.0])), [0.5, 0.5])
    assert m.kosinus([1, 2], [2, 4]) == pytest.approx(1.0)


def test_alarm_k_of_n_ve_histerezis():
    a = Alarm(0.6, 0.3, k=3, n=4, kapatma=4)
    durum = [a.guncelle(p) for p in [0.9, 0.1, 0.9, 0.9, 0.5, 0.5, 0.2, 0.2, 0.2, 0.2, 0.9]]
    #                                  1    0    1    1 -> ON at index 3; 0.5 keeps ON (>= t_off); 4x0.2 -> OFF
    assert durum == [False, False, False, True, True, True, True, True, True, False, False]


def test_alarm_t_off_kontrol():
    with pytest.raises(ValueError):
        Alarm(0.5, 0.5)


def test_olay_degerlendirme():
    ayar = {"t_on": 0.5, "t_off": 0.3, "k": 3, "n": 4, "kapatma": 4}
    p = [0.0] * 40 + [0.9] * 20 + [0.0] * 40 + [0.9] * 8 + [0.0] * 12   # hop 0.25 s
    b = alarm_bolumleri(p, 0.25, 0.96, ayar)
    assert len(b) == 2
    s = olay_degerlendir(b, [(10.5, 15.5)], toplam_s=30.0)
    assert s["tespit"] == 1 and s["yanlis_alarm"] == 1
    assert 0 <= s["gecikmeler"][0] < 2.0
