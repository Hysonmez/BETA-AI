"""ADR-0028 (INT8 calibration grid for the wide candidates): training/int8_calib_grid.py grid, sets and rule.

Nothing here needs TIDL, a board or the network; the test split is never read."""

import json
from pathlib import Path

import numpy as np
import pytest

from training import int8_calib_grid as g
from training.make_val_emul import PER_CLASS, SEED

ROOT = Path(__file__).resolve().parents[1]


def test_grid_is_small_and_fixed():
    assert list(g.GRID) == ["G0", "G1", "G2", "G3", "G4", "G5"]
    assert g.AGREEMENT_MIN == 0.99 and g.BOARD_AGREEMENT_MIN == 0.98
    assert g.CANDIDATES == ("E09w2", "E09w4")
    assert [g.GRID[c]["n16"] for c in g.GRID] == [0, 0, 0, 2, 4, g.FULL_16]


def test_g0_is_the_adr26_setting():
    c = g.compile_args("G0")
    assert (c["frames"], c["tensor_bits"], c["calib"]) == (64, 8, "calib_120")
    assert c["compile_args"] == "--iterations 5 --accuracy-level 1"


def test_g1_to_g5_share_the_g1_calibration():
    for cfg in ("G1", "G2", "G3", "G4", "G5"):
        c = g.compile_args(cfg)
        assert c["frames"] == 510 and c["calib"] == "calib_510"
        assert "--iterations 25" in c["compile_args"]
    assert g.compile_args("G5")["tensor_bits"] == 16
    assert "channel_wise_quantization=1" in g.compile_args("G2")["compile_args"]
    assert "--accuracy-level 9" in g.compile_args("G2")["compile_args"]


def test_mixed_precision_names_are_tidl_layer_outputs():
    g3 = g.GRID["G3"]["opts"]
    assert g3["advanced_options:output_feature_16bit_names_list"] == "/features/features.0/act/Relu_output_0,logits"
    assert g3["advanced_options:params_16bit_names_list"] == g3["advanced_options:output_feature_16bit_names_list"]
    names = g.GRID["G4"]["opts"]["advanced_options:params_16bit_names_list"].split(",")
    assert len(names) == 4 and names[-1] == "logits" and all("Relu_output_0" in n for n in names[:3])
    parts = g.compile_args("G4")["compile_args"].split()
    assert parts.count("--opt") == 2  # each value is one shell word (no spaces in the name lists)


def test_s2_is_disjoint_stratified_and_deterministic():
    y = np.repeat([0, 1, 2], [400, 500, 450])
    s1 = g.s1_indices(y, 3)
    rng = np.random.default_rng(SEED)
    ref = np.concatenate([rng.choice(np.where(y == k)[0], PER_CLASS, replace=False) for k in range(3)])
    assert np.array_equal(s1, ref)
    s2 = g.s2_indices(y, 3, s1)
    assert len(s2) == 3 * g.S2_PER_CLASS and np.bincount(y[s2]).tolist() == [g.S2_PER_CLASS] * 3
    assert not set(s1.tolist()) & set(s2.tolist())
    assert len(set(s2.tolist())) == len(s2)
    assert np.array_equal(s2, g.s2_indices(y, 3, s1))


def test_macro_f1():
    y = np.array([0, 0, 1, 1, 2, 2])
    assert g.macro_f1(y, y, 3) == 1.0
    p = np.array([0, 1, 1, 1, 2, 0])
    f0, f1, f2 = 0.5, 0.8, 2 / 3
    assert g.macro_f1(y, p, 3) == pytest.approx((f0 + f1 + f2) / 3)


def _row(agree, ok=True):
    return {"offload_ok": ok, "s1": {"agreement": agree}}


def test_select_prefers_fewest_16bit_then_agreement():
    cells = {"E09w2": {"G0": _row(0.95), "G1": _row(0.992), "G2": _row(0.996), "G3": _row(1.0), "G5": _row(1.0)}}
    r = g.select(cells)
    assert r["chosen"] == {"candidate": "E09w2", "config": "G2"}
    assert r["per_candidate"]["E09w2"]["passing"] == ["G1", "G2", "G3", "G5"]


def test_select_tie_goes_to_lower_config_and_offload_is_required():
    cells = {"E09w2": {"G1": _row(0.996), "G2": _row(0.996), "G0": _row(1.0, ok=False)}}
    assert g.select(cells)["chosen"]["config"] == "G1"


def test_select_candidate_order_and_negative():
    cells = {"E09w2": {"G4": _row(0.992)}, "E09w4": {"G1": _row(1.0)}}
    assert g.select(cells)["chosen"] == {"candidate": "E09w2", "config": "G4"}
    cells = {"E09w2": {"G0": _row(0.9884)}, "E09w4": {"G5": _row(0.9845)}}
    r = g.select(cells)
    assert r["chosen"] is None and r["per_candidate"]["E09w4"]["best"] is None


def test_threshold_boundary_n258():
    assert 256 / 258 >= g.AGREEMENT_MIN > 255 / 258
    assert g.confirm({"agreement": 505 / 510}) and not g.confirm({"agreement": 504 / 510})


def test_offload_ok():
    cr = {"success": True, "subgraphs": 1, "nodes_delegated": 11, "nodes_total": 11, "not_delegated_nodes": []}
    er = {"ep_offload": {"subgraphs": 1, "offloaded": 11, "total": 11}}
    assert g.offload_ok(cr, er)
    assert not g.offload_ok(dict(cr, subgraphs=2), er)
    assert not g.offload_ok(dict(cr, nodes_delegated=10), er)
    assert not g.offload_ok(cr, {"ep_offload": {"subgraphs": 1, "offloaded": 10, "total": 11}})
    assert not g.offload_ok(cr, {})


def test_score_and_feature_bits(tmp_path):
    cpu = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0]], np.float32)
    emu = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]], np.float32)
    np.save(tmp_path / "s1_cpu.npy", cpu)
    np.save(tmp_path / "s1_tidl.npy", emu)
    s = g.score(tmp_path, "s1", np.array([0, 1, 2, 1]))
    assert (s["n"], s["agree"], s["agreement"]) == (4, 3, 0.75)
    assert s["macro_f1_fp32"] == 1.0 and s["delta_macro_f1"] < 0
    d = tmp_path / "artifacts" / "tempDir" / "subgraph_0_tidl_net"
    d.mkdir(parents=True)
    d.joinpath("bufinfolog_0.csv").write_text(
        "Layer, Type, outW, Out-Write-width, \n"
        " 0, TIDL_DataLayer, 128, 512, \n"
        " 1, TIDL_DataConvertLayer, 128, 256, \n"
        " 2, TIDL_ConvolutionLayer, 128, 256, \n"
        " 3, TIDL_PoolingLayer, 64, 64, \n"
        " 9, TIDL_InnerProductLayer, 3, 6, \n")
    fb = g.feature_bits(tmp_path / "artifacts")
    assert fb["n_16bit"] == 2 and [x["bytes_per_elem"] for x in fb["layers"]] == [2, 1, 2]
    assert g.feature_bits(tmp_path / "nothing") == {"available": False}


def test_select_cli_from_files(tmp_path):
    sets = tmp_path / "sets"
    res = tmp_path / "res"
    for cand in g.CANDIDATES:
        (sets / cand).mkdir(parents=True)
        np.save(sets / cand / "s1_labels.npy", np.array([0, 1, 2, 1]))
        np.save(sets / cand / "s2_labels.npy", np.array([0, 1, 2]))
        for cfg, agree in (("G0", 3), ("G1", 4)):
            d = res / cand / cfg
            d.mkdir(parents=True)
            d.joinpath("compile_report.json").write_text(json.dumps(
                {"success": True, "subgraphs": 1, "nodes_delegated": 11, "nodes_total": 11,
                 "not_delegated_nodes": [], "artifacts": []}))
            d.joinpath("emulate_report.json").write_text(json.dumps(
                {"ep_offload": {"subgraphs": 1, "offloaded": 11, "total": 11}}))
            e = np.eye(3, dtype=np.float32)[[0, 1, 2, 1]]
            np.save(d / "s1_cpu.npy", e)
            np.save(d / "s1_tidl.npy", e if agree == 4 else np.eye(3, dtype=np.float32)[[0, 1, 2, 0]])
    out = tmp_path / "sel.json"
    g.main(["select", "--results", str(res), "--sets", str(sets), "--out", str(out)])
    sel = json.loads(out.read_text())
    assert sel["chosen"] == {"candidate": "E09w2", "config": "G1"}
    d = res / "E09w2" / "G1"
    np.save(d / "s2_cpu.npy", np.eye(3, dtype=np.float32))
    np.save(d / "s2_tidl.npy", np.eye(3, dtype=np.float32))
    conf = tmp_path / "conf.json"
    for ep, ok in (({"subgraphs": 1, "offloaded": 11, "total": 11}, True),
                   ({"subgraphs": 1, "offloaded": 10, "total": 11}, False),
                   ({"subgraphs": 1}, False),
                   (None, False)):
        d.joinpath("emulate_s2_report.json").write_text(json.dumps({"ep_offload": ep}))
        g.main(["confirm", "--results", str(res), "--sets", str(sets), "--selection", str(out), "--out", str(conf)])
        assert json.loads(conf.read_text())["confirmed"] is ok


def test_emulation_offload_ok_handles_null_and_partial():
    assert g.emulation_offload_ok({"ep_offload": {"subgraphs": 1, "offloaded": 11, "total": 11}})
    assert not g.emulation_offload_ok({"ep_offload": {"subgraphs": 2, "offloaded": 11, "total": 11}})
    assert not g.emulation_offload_ok({"ep_offload": {"subgraphs": 1, "offloaded": 10, "total": 11}})
    assert not g.emulation_offload_ok({"ep_offload": None})
    assert not g.emulation_offload_ok({})


def test_docstring_usage_matches_cli():
    assert "--labels" not in g.__doc__ and "select --results <dir> --sets" in g.__doc__


def test_run_on_host_passes_emu_args_and_defaults_unchanged():
    s = (ROOT / "training" / "tidl" / "run_on_host.sh").read_text()
    assert 'EMU_ARGS=${EMU_ARGS:-}' in s and "$test_arg $EMU_ARGS" in s
    assert "run_times.txt" in s and "start_utc=" in s and "end_utc=" in s
    assert '"mkdir -p $WORK/tidl $WORK/models $WORK/out" < /dev/null' in s
    e = (ROOT / "training" / "tidl" / "emulate_compare.py").read_text()
    assert 'default="emulate_report.json"' in e and "--save-outputs" in e


_DATA = Path("~/code/tiny-aero-data").expanduser()


@pytest.mark.skipif(not (_DATA / "adr26" / "calib" / "E09w2").exists(), reason="needs the local ADR-0026 data")
def test_calib_recipe_reproduces_adr26_file():
    """per_class=40 reproduces the 120-window set training/package_model.py wrote for ADR-0026, bit for bit."""
    m = json.loads((_DATA / "adr26" / "pkg" / "E09w2" / "manifest.json").read_text())
    a = g.build_calib(_DATA / "processed" / "uavfd_375hz_w128" / "train.npz", m, 40)
    ref = np.load(next((_DATA / "adr26" / "calib" / "E09w2").glob("tmn-*_calib.npy")))
    assert a.dtype == ref.dtype and np.array_equal(a, ref)
