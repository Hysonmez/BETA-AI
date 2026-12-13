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


# --------------------------------------------------------------------------- ADR-0022 (C) flight breakdown


def _write_toy_test_dir(d):
    import json

    (d / "siniflar.txt").write_text("normal\nabnormal_vibration\nimpact_or_shock\n", encoding="utf-8")
    rows = [("s1", 0, "normal", "no-fault5", "NO_FAULT5", 1.0, None),
            ("s2", 1, "abnormal_vibration", "fault-m4-5", "FAULT_M4_5", 2.0, None),
            ("s3", 2, "impact_or_shock", "no-fault5", "NO_FAULT5", 1.0, "normal"),
            ("s4", 2, "impact_or_shock", "fault-m4-5", "FAULT_M4_5", 9.0, "abnormal_vibration")]
    lines = ["dosya_adi,sinif_no,sinif,grup,kaynak,ornekleme_hz,sha256"]
    src = []
    for n, k, c, g, f, t0, base in rows:
        lines.append(f"{n},{k},{c},{g},x,375,0")
        s = {"dosya_adi": n, "imu": 0, "t0": t0, "flight": f}
        if base:
            s["base_label"] = base
        src.append(s)
    (d / "etiketler.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (d / "kaynak_bilgisi.json").write_text(json.dumps(src), encoding="utf-8")


def test_flight_breakdown_toy(tmp_path):
    from training.flight_breakdown import breakdown, load_labels, official_check

    _write_toy_test_dir(tmp_path)
    classes, lab, src = load_labels(tmp_path)
    pred = {"s1": "normal", "s2": "normal", "s3": "impact_or_shock", "s4": "impact_or_shock"}
    rows = [{"dosya_adi": k, "gercek": lab[k]["sinif"], "tahmin": v} for k, v in pred.items()]
    ref = {"metrik_degeri": 0.555556, "ornek_sayisi": 4, "ek_metrikler": {"gercek_veri_macro_f1": 0.333333}}
    chk = official_check(rows, classes, lab, ref)
    assert chk["reproduces_exactly"], chk
    b = breakdown(rows, classes, lab, src)
    assert b["per_flight"]["fault-m4-5"]["real"]["k"] == 0 and b["per_flight"]["no-fault5"]["all"]["p"] == 1.0
    ib = b["impact_base_windows"]
    assert ib["n_distinct_impact_base_windows"] == 2 and ib["impact_samples_whose_base_is_also_a_real_sample"] == 1
    assert ib["n_distinct_base_windows_all_samples"] == 3
    assert b["errors_by_flight_true_pred"] == {"fault-m4-5:abnormal_vibration->normal": 1}
    ref_bad = dict(ref, metrik_degeri=0.9)
    assert not official_check(rows, classes, lab, ref_bad)["reproduces_exactly"]


def test_flight_breakdown_reproduces_committed_official_results():
    from training.flight_breakdown import RUNS, ROOT, run

    if not all((ROOT / str(c["predictions"])).is_file() for c in RUNS.values()):
        pytest.skip("committed prediction files not present")
    res = run()
    for e in res["runs"].values():
        assert e["official_check"]["reproduces_exactly"], e["official_check"]
