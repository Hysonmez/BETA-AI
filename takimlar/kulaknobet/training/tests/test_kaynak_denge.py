"""Source-level checks added 16 Dec after full_01 (DJI Flip site shortcut): per-source threshold, per-source report,
per-source balanced sampling."""
from collections import Counter

import numpy as np
import pytest

from metrikler import fa_butcesi_esigi, kaynak_esigi, kaynak_raporu


def _veri():
    rng = np.random.default_rng(0)
    # big easy source: 1000 negatives near 0.1; small hard source: 200 negatives near 0.6; positives near 0.9
    y = np.r_[np.zeros(1000), np.zeros(200), np.ones(300)].astype(int)
    p = np.r_[rng.uniform(0, 0.2, 1000), rng.uniform(0.4, 0.8, 200), rng.uniform(0.7, 1.0, 300)]
    k = np.array(["kolay"] * 1000 + ["zor"] * 200 + ["kolay"] * 150 + ["zor"] * 150)
    return y, p, k


def test_kaynak_esigi_worst_source_decides():
    y, p, k = _veri()
    havuz = fa_butcesi_esigi(y, p, 0.02)
    esik, detay = kaynak_esigi(y, p, k, 0.02, en_az_negatif=100)
    assert set(detay) == {"kolay", "zor"}
    assert esik == pytest.approx(max(detay.values()))
    assert esik >= havuz
    r = kaynak_raporu(y, p, k, esik)
    assert r["zor"]["fpr"] <= 0.02 and r["kolay"]["fpr"] <= 0.02
    # pooled threshold hides the hard source
    assert kaynak_raporu(y, p, k, havuz)["zor"]["fpr"] > 0.02


def test_kaynak_esigi_ignores_small_sources():
    y, p, k = _veri()
    esik, detay = kaynak_esigi(y, p, k, 0.02, en_az_negatif=500)
    assert set(detay) == {"kolay"}
    assert esik == pytest.approx(max(fa_butcesi_esigi(y, p, 0.02), detay["kolay"]))


def test_kaynak_raporu_counts():
    y, p, k = _veri()
    r = kaynak_raporu(y, p, k, 0.5)
    assert r["kolay"]["n_neg"] == 1000 and r["kolay"]["n_pos"] == 150
    assert r["zor"]["n_neg"] == 200 and r["zor"]["n_pos"] == 150


def _kume(denge):
    from egit import EgitimKumesi, Havuz, Klip
    ses = lambda s: np.zeros(int(s * 16000), np.int16)
    drone = [Klip(ses(120), 1, "train", f"d{i}", "site", "x") for i in range(30)] + \
            [Klip(ses(1), 1, "train", f"i{i}", "itu", "x") for i in range(30)]
    arka = [Klip(ses(300), 0, "train", f"b{i}", "site", "x") for i in range(3)] + \
           [Klip(ses(2), 0, "train", f"r{i}", "site", "x") for i in range(40)] + \
           [Klip(ses(1), 0, "train", f"j{i}", "itu", "x") for i in range(30)] + \
           [Klip(ses(10), 0, "train", f"f{i}", "fsd50k", "x") for i in range(50)]
    return EgitimKumesi(Havuz(drone, None, 600), Havuz(arka, None, 600), None, 10, 1, artirma=False, denge=denge)


def test_kaynak_denge_balances_labels_within_source():
    kume = _kume({"site": 2.0, "itu": 1.0, "fsd50k": 1.0})
    rng = np.random.default_rng(3)
    say = Counter()
    for _ in range(20000):
        e, klip = kume.etiket_ve_klip(rng)
        say[(klip.kaynak if klip is not None else "?", e)] += 1
    assert say[("?", 0)] == 0
    oran = say[("site", 1)] / (say[("site", 1)] + say[("site", 0)])
    assert 0.47 < oran < 0.53                       # 50/50 inside the shared site
    assert say[("fsd50k", 1)] == 0
    pay = kume.etiket_paylari()
    assert pay["site:drone"] == pytest.approx(0.25) and pay["fsd50k:arka_plan"] == pytest.approx(0.25)


def test_klip_tavan_weights_long_recordings():
    kume = _kume({"site": 1.0})
    p = dict(zip([k.grup for k in kume.arka.kaynaklar["site"]], kume.arka.klip_p["site"]))
    uzun = sum(v for g, v in p.items() if g.startswith("b"))     # 3 x 300 s vs 40 x 2 s
    assert uzun > 0.9


def test_default_scheme_unchanged():
    kume = _kume(None)
    assert kume.denge_adlar is None
    rng = np.random.default_rng(3)
    etiketler = [kume.etiket_ve_klip(rng)[0] for _ in range(4000)]
    assert 0.47 < np.mean(etiketler) < 0.53
