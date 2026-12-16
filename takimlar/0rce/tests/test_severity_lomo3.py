"""ADR-0033: LOMO severity checkpoints resolve per seed, missing ones fail loudly, parity and 3-seed summaries."""

import copy

import pytest

pytest.importorskip("scipy")

import training.rigour_common as rc  # noqa: E402
import training.severity_controls as sc  # noqa: E402

FOLDS = tuple(rc.FOLDS)


def _make_runs(tmp_path, folds, seeds):
    for f in folds:
        for s in seeds:
            d = (tmp_path / ("lomo_runs" if s == 1 else "lomo_runs_adr0022")) / f"{f}_s{s}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "last.pt").write_bytes(b"x")


@pytest.fixture
def fake_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "LOMO_RUNS", tmp_path / "lomo_runs")
    monkeypatch.setattr(rc, "LOMO_RUNS_ADR0022", tmp_path / "lomo_runs_adr0022")
    return tmp_path


def test_checkpoint_paths_use_seed_specific_directories(fake_dirs):
    _make_runs(fake_dirs, FOLDS, (1, 2, 3))
    paths = sc.checkpoint_paths(FOLDS, (1, 2, 3))
    assert len(paths) == 15
    for (f, s), p in paths.items():
        assert p.is_file()
        assert p.parent.name == f"{f}_s{s}"
        assert p.parent.parent.name == ("lomo_runs" if s == 1 else "lomo_runs_adr0022")


def test_seeds_2_and_3_are_not_looked_up_in_seed1_directory(fake_dirs):
    # The old bug: seeds 2-3 under lomo_runs/ (where only *_s1 lives) -> silently skipped.
    _make_runs(fake_dirs, FOLDS, (1, 2, 3))
    assert not any((fake_dirs / "lomo_runs" / f"{f}_s2").exists() for f in FOLDS)
    assert sc.checkpoint_paths(FOLDS, (2,))[("M1", 2)].parent.parent.name == "lomo_runs_adr0022"


def test_missing_checkpoint_is_a_loud_error_listing_all(fake_dirs):
    _make_runs(fake_dirs, FOLDS, (1, 2))  # seed 3 missing for every fold
    with pytest.raises(FileNotFoundError) as ei:
        sc.checkpoint_paths(FOLDS, (1, 2, 3))
    msg = str(ei.value)
    assert "5 fold x seed" in msg
    for f in FOLDS:
        assert f"{f}_s3" in msg


def test_e4_rows_fails_before_any_work_when_a_checkpoint_is_missing(fake_dirs, monkeypatch):
    pytest.importorskip("torch")
    _make_runs(fake_dirs, FOLDS, (1,))

    def boom(*_a, **_k):  # data must not be touched before the checkpoint check
        raise AssertionError("loaded data before checking checkpoints")

    monkeypatch.setattr(sc.np, "load", boom)
    with pytest.raises(FileNotFoundError):
        sc.e4_rows([1, 2, 3], threads=1)


def _row(f1, ks, ns=(100, 100, 100)):
    names = ("FAULT_X_10", "FAULT_X_5", "NO_FAULTX")
    return {"severity_macro_f1": f1,
            "per_flight": {nm: {"k": k, "n": n, "p": round(k / n, 4)} for nm, k, n in zip(names, ks, ns)}}


def _ref():
    return {f"{f}_s1": _row(0.5 + 0.05 * i, (50 + i, 60, 70)) for i, f in enumerate(FOLDS)}


def test_parity_exact():
    ref = _ref()
    assert sc.parity_check(copy.deepcopy(ref), ref)["verdict"] == "BIREBIR"


def test_parity_within_tolerance():
    ref = _ref()
    new = copy.deepcopy(ref)
    new["M2_s1"]["severity_macro_f1"] = round(ref["M2_s1"]["severity_macro_f1"] + 0.0015, 4)
    assert sc.parity_check(new, ref)["verdict"] == "TOLERANS_ICINDE"


def test_parity_fails_on_large_or_structural_difference():
    ref = _ref()
    new = copy.deepcopy(ref)
    new["M3_s1"]["severity_macro_f1"] = round(ref["M3_s1"]["severity_macro_f1"] + 0.01, 4)
    assert sc.parity_check(new, ref)["verdict"] == "TUTMADI"
    new = copy.deepcopy(ref)
    new["M3_s1"]["per_flight"]["FAULT_X_5"]["k"] += 2  # 2 > 0.005 * 100
    assert sc.parity_check(new, ref)["verdict"] == "TUTMADI"
    new = copy.deepcopy(ref)
    new["M3_s1"]["per_flight"]["FAULT_X_5"]["n"] = 99
    assert sc.parity_check(new, ref)["verdict"] == "TUTMADI"
    new = copy.deepcopy(ref)
    del new["M6_s1"]
    assert sc.parity_check(new, ref)["verdict"] == "TUTMADI"


def _runs(table):
    return {f"{f}_s{s}": _row(v, (50, 60, 70)) for f, vals in table.items() for s, v in zip((1, 2, 3), vals)}


def test_summary_values_and_k1():
    table = {"M1": (0.33, 0.35, 0.37), "M2": (0.49, 0.65, 0.60), "M3": (0.83, 0.80, 0.86),
             "M5": (0.66, 0.60, 0.62), "M6": (0.57, 0.55, 0.59)}
    s = sc.summarise_seeds(_runs(table))
    assert s["per_fold"]["M1"]["mean"] == pytest.approx(0.35)
    assert s["per_fold"]["M1"]["sd"] == pytest.approx(0.02)
    assert s["per_fold"]["M1"]["near_chance"] is True
    assert s["per_fold"]["M2"]["range"] == pytest.approx(0.16)
    assert s["per_seed"]["1"]["median"] == pytest.approx(0.57)
    # seed means: 0.35, 0.58, 0.83, 0.6267, 0.57 -> median 0.58
    assert s["primary_M_median_of_seed_means"] == pytest.approx(0.58)
    assert s["rule_outcome"] == "K1"
    assert s["large_seed_variability_note"] is True and s["fold_of_max_range"] == "M2"
    assert s["n_runs"] == 15 and s["folds_with_mean_ge_test"] == 1


@pytest.mark.parametrize("v,outcome", [(0.65, "K1"), (0.70, "K3"), (0.75, "K2"), (0.80, "K2")])
def test_rule_boundaries(v, outcome):
    s = sc.summarise_seeds(_runs({f: (v, v, v) for f in FOLDS}))
    assert s["primary_M_median_of_seed_means"] == pytest.approx(v)
    assert s["rule_outcome"] == outcome
    assert s["large_seed_variability_note"] is False


def test_committed_reference_is_seed1_only_and_unchanged():
    import json

    ref = json.loads(sc.REF_E4.read_text())["e4_lomo_severity"]
    assert sorted(ref["runs"]) == [f"{f}_s1" for f in FOLDS]
    assert ref["median"] == 0.5724


def test_lomo_refuses_extra_seeds_to_protect_reference():
    import pytest
    from training import severity_controls as sc
    with pytest.raises(SystemExit):
        sc.main(["lomo", "--seeds", "1,2,3"])
