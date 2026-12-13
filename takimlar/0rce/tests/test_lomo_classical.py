"""ADR-0022 (A)/(B): comparison rule, paired bootstrap, fold metrics, RF feature set."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from training.lomo_classical import (compare_rule, heldout_metrics, paired_block_bootstrap,  # noqa: E402
                                     summarize)
from training.rigour_common import macro_f1, real_f1_2class  # noqa: E402


def test_compare_rule_thresholds():
    assert compare_rule(0.7899, 0.7399) == "rf_better"
    assert compare_rule(0.6899, 0.7399) == "cnn_better"
    assert compare_rule(0.7800, 0.7399) == "no_difference"
    assert compare_rule(0.7000, 0.7399) == "no_difference"


def test_summarize():
    s = summarize([0.1, 0.5, 0.3])
    assert s == {"median": 0.3, "min": 0.1, "max": 0.5, "mean": 0.3, "n": 3}


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    flights = np.where(np.arange(n) < n // 2, "A", "B")
    blocks = np.arange(n) // 20
    return rng, y, flights, blocks


def test_paired_bootstrap_identical_predictions_is_zero():
    rng, y, f, b = _toy()
    p = np.where(rng.random(len(y)) < 0.8, y, 1 - y)
    r = paired_block_bootstrap(y, p, p.copy(), f, b, n_boot=200)
    assert r["point"] == 0.0 and r["ci95"] == [0.0, 0.0] and r["share_boot_above_0"] == 0.0


def test_paired_bootstrap_detects_better_model():
    rng, y, f, b = _toy(seed=1)
    good = np.where(rng.random(len(y)) < 0.95, y, 1 - y)
    bad = np.where(rng.random(len(y)) < 0.6, y, 1 - y)
    r = paired_block_bootstrap(y, good, bad, f, b, n_boot=300)
    assert r["point"] > 0.2 and r["ci95"][0] > 0 and r["share_boot_above_0"] == 1.0
    assert r["n_blocks"] == len(np.unique(b))


def test_heldout_metrics_matches_definitions():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 2, 2, 0])
    g = np.array(["N", "N", "F", "F", "F", "N"])
    e = heldout_metrics(y, p, g)
    real = y != 2
    assert e["real_macro_f1"] == round(macro_f1(y[real], p[real]), 4)
    assert e["real_macro_f1_2class"] == round(real_f1_2class(y[real], p[real]), 4)
    assert e["macro_f1_3class"] == round(macro_f1(y, p), 4)
    assert e["impact_recall"] == 0.5 and e["real_windows_called_impact"] == 1
    assert e["per_flight_accuracy"]["N"]["k"] == 1 and e["per_flight_accuracy"]["F"]["n"] == 2


def test_rf_uses_84_six_axis_features():
    from training.baselines import CHANNELS, extract_features, feature_columns

    x = np.random.default_rng(0).normal(size=(3, 128, 6)).astype(np.float32)
    F, names = extract_features(x, 375.0)
    cols = feature_columns(names, CHANNELS[:6])
    assert len(cols) == 84 and F.shape[1] == 112
    assert all(not names[i].startswith(("acc_mag", "gyr_mag")) for i in cols)
