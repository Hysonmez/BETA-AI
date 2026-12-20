"""ADR-0035 helpers (no data needed)."""

import numpy as np
import pytest

from training.learn_monitor_lomo import balanced_from_confusion, decide, fold_flights, rates_at_threshold


def test_fold_flights_no_test_and_control():
    f = fold_flights("M1")
    assert f["paired_healthy"] == "NO_FAULT1"
    assert f["faulty"] == ["FAULT_M1_5", "FAULT_M1_10"]
    assert f["control_healthy"] == ["NO_FAULT2", "NO_FAULT3", "NO_FAULT4"]
    for fold in ("M1", "M2", "M3", "M5", "M6"):
        g = fold_flights(fold)
        allf = [g["paired_healthy"], *g["faulty"], *g["control_healthy"]]
        assert not set(allf) & {"NO_FAULT5", "NO_FAULT6", "FAULT_M4_5", "FAULT_M4_10"}
        assert g["paired_healthy"] not in g["control_healthy"]


def test_balanced_from_confusion_counts_impact_as_detected_and_ignores_impact_row():
    cm = [[319, 386, 0], [1310, 1870, 10], [4, 2, 1936]]
    r = balanced_from_confusion(cm)
    assert r["n_healthy"] == 705 and r["n_faulty"] == 3190
    assert r["tnr"] == pytest.approx(319 / 705)
    assert r["tpr"] == pytest.approx(1880 / 3190)
    assert r["balanced"] == pytest.approx((319 / 705 + 1880 / 3190) / 2)


def test_rates_at_threshold_strict_greater():
    neg = np.array([0.5, 1.0, 2.0, 0.1])
    pos = np.array([1.0, 3.0, 4.0])
    r = rates_at_threshold(neg, pos, 1.0)
    assert r["false_alarm"]["k"] == 1 and r["false_alarm"]["n"] == 4
    assert r["detection"]["k"] == 2 and r["detection"]["n"] == 3
    assert r["balanced"] == pytest.approx(round((2 / 3 + 0.75) / 2, 4))


def _rows(auroc, bal_det, bal_clf, ctrl, bal_x):
    return {f"M{i}": {"auroc": auroc[i], "bal_det": bal_det[i], "bal_clf": bal_clf[i], "auroc_ctrl": ctrl[i],
                      "bal_x": bal_x[i]} for i in range(5)}


def test_decide_not_supported_when_auroc_low():
    r = decide(_rows([0.6] * 5, [0.9] * 5, [0.5] * 5, [0.5] * 5, [0.9] * 5))
    assert r["verdict"] == "DESTEKLENMEDI"


def test_decide_not_supported_when_only_3_folds_better():
    r = decide(_rows([0.9] * 5, [0.9, 0.9, 0.9, 0.4, 0.5], [0.5] * 5, [0.5] * 5, [0.9] * 5))
    assert r["verdict"] == "DESTEKLENMEDI"  # 0.5 > 0.5 is not an improvement


def test_decide_supported_fault_specific_and_confounded():
    ok = decide(_rows([0.9] * 5, [0.8] * 5, [0.6] * 5, [0.7] * 5, [0.7] * 5))
    assert ok["verdict"] == "DESTEKLENDI_ARIZAYA_OZGU"
    conf = decide(_rows([0.9] * 5, [0.8] * 5, [0.6] * 5, [0.85] * 5, [0.7] * 5))
    assert conf["verdict"] == "DESTEKLENDI_UCUS_KIMLIGIYLE_KARISIK"
    conf2 = decide(_rows([0.9] * 5, [0.8] * 5, [0.6] * 5, [0.5] * 5, [0.55] * 5))
    assert conf2["verdict"] == "DESTEKLENDI_UCUS_KIMLIGIYLE_KARISIK"
