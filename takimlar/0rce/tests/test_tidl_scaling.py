"""ADR-0025 (TIDL vs CPU crossover over width x static batch): compile_tidl.py --batch, scaling_grid.py,
tidl_perf.py variant loop and scripts/tidl_scaling_session.sh.

Nothing here needs TIDL, a board, root or the network: compile_tidl.py runs against a fake onnxruntime that
records what the TIDL compilation session would receive; the variant loop and the session script run as dry
runs (TINY_AERO_DRY_RUN=1: TIDL never tried, CPU only) on tiny generated probe folders."""

import gzip
import hashlib
import json
import subprocess
import sys
import tarfile
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "tidl_scaling_session.sh"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "training" / "tidl"))

import compile_tidl as ct  # noqa: E402
import scaling_grid as sg  # noqa: E402
import tidl_perf as tp  # noqa: E402


# ------------------------------------------------------------------------------------------ helpers
def tiny_onnx(path: Path, batch: int, seed: int = 0) -> None:
    """Flatten + Gemm, input imu [B,6,1,128] -> logits [B,3] (a stand-in probe, CPU-runnable)."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    w = np.random.default_rng(seed).standard_normal((768, 3)).astype(np.float32) * 0.01
    g = helper.make_graph(
        [helper.make_node("Flatten", ["imu"], ["f"], axis=1), helper.make_node("Gemm", ["f", "W"], ["logits"])],
        "probe", [helper.make_tensor_value_info("imu", TensorProto.FLOAT, [batch, 6, 1, 128])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [batch, 3])],
        initializer=[numpy_helper.from_array(w, "W")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 11)])
    m.ir_version = 6
    onnx.save(m, str(path))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fake_work(tmp_path: Path) -> Path:
    """A scaling work folder as `export` + `compile` leave it: w1_b1 compiled, w1_b8 compiled, w2_b1 failed."""
    work = tmp_path / "work"
    (work / "onnx").mkdir(parents=True)
    comp = work / "compiled"
    variants = []
    for vid, m, b, ok in (("w1_b1", 1, 1, True), ("w1_b8", 1, 8, True), ("w2_b1", 2, 1, False)):
        tiny_onnx(work / "onnx" / f"{vid}.onnx", b, seed=m)
        widths = [w * m for w in sg.BASE_WIDTHS]
        variants.append({"id": vid, "width_mult": m, "widths": widths, "kernels": list(sg.KERNELS), "batch": b,
                         "seed": sg.SEED_BASE + m, "macs_per_window": sg.macs_per_window(widths), "params": 100 * m,
                         "onnx": f"onnx/{vid}.onnx", "input_shape": [b, 6, 1, 128]})
        (comp / vid).mkdir(parents=True)
        (comp / f"{vid}.run.log").write_text("line\n\x1b[31mERROR: boom\x1b[0m\n")
        if ok:
            art = comp / vid / "artifacts"
            (art / "tempDir").mkdir(parents=True)
            (art / "allowedNode.txt").write_text("1\n2\n0 1\n")
            (art / "onnxrtMetaData.txt").write_text("meta\n")
            (art / "subgraph_0_tidl_net.bin").write_bytes(b"net" * 10)
            (art / "subgraph_0_tidl_io_1.bin").write_bytes(b"io" * 10)
            (art / "tempDir" / "debug.svg").write_text("<svg/>")
            rep = {"success": True, "subgraphs": 1, "nodes_delegated": 2, "nodes_total": 2, "not_delegated_nodes": [],
                   "timings_s": {"total_compile": 1.0}, "log_errors": [],
                   "artifacts": [{"path": "subgraph_0_tidl_net.bin", "bytes": 30, "sha256": "x"},
                                 {"path": "tempDir/subgraph_0_tidl_net.bin", "bytes": 30, "sha256": "x"}]}
            (comp / vid / "compile_report.json").write_text(json.dumps(rep))
            (comp / vid / "emulate_report.json").write_text(json.dumps(
                {"windows": 8, "calls": 8 // b, "max_abs_diff": 0.1, "max_abs_diff_rel_to_logit_range": 0.05,
                 "argmax_agreement": 1.0}))
            (comp / f"{vid}.rc").write_text("0\n")
            (comp / f"{vid}.emu.rc").write_text("0\n")
        else:
            (comp / f"{vid}.rc").write_text("134\n")
    (work / "grid.json").write_text(json.dumps({"variants": variants, "not": sg.PROBE_NOTE}))
    return work


# ------------------------------------------------------------------------------------------ compile_tidl --batch
def test_calibration_tensors_batch1_is_the_historical_slicing():
    calib = np.arange(120 * 768, dtype=np.float32).reshape(120, 6, 1, 128)
    for frames in (1, 64, 120, 500):
        got = ct.calibration_tensors(calib, frames, 1)
        old = [calib[i:i + 1] for i in range(min(frames, calib.shape[0]))]  # pre-ADR-0025 loop
        assert len(got) == len(old) and all(np.array_equal(a, b) for a, b in zip(got, old))


def test_calibration_tensors_batched_use_each_window_once():
    calib = np.arange(120 * 768, dtype=np.float32).reshape(120, 6, 1, 128)
    got = ct.calibration_tensors(calib, 64, 32)
    assert len(got) == 3 and all(t.shape == (32, 6, 1, 128) for t in got)
    assert np.array_equal(np.concatenate(got), calib[:96])
    assert len(ct.calibration_tensors(calib, 64, 8)) == 15 and len(ct.calibration_tensors(calib, 4, 8)) == 4
    assert ct.calibration_tensors(calib[:7], 64, 8) == []
    with pytest.raises(ValueError):
        ct.calibration_tensors(calib, 64, 0)


HISTORICAL_REPORT_KEYS = {
    "onnx", "onnx_sha256", "success", "subgraphs", "nodes_delegated", "nodes_total", "allowed_node_subgraphs",
    "log_core_summary", "log_final_line", "log_tidl_layer_optimization", "log_parser_verdicts", "log_errors",
    "log_cpu_fallback_reasons", "not_delegated_nodes", "op_types", "options", "calibration", "versions",
    "timings_s", "artifacts"}


def _fake_ort(fed):
    class Sess:
        def __init__(self, path, providers, provider_options, sess_options):
            self.opts = provider_options[0]
            art = Path(self.opts["artifacts_folder"])
            (art / "allowedNode.txt").write_text("1\n2\n0 1\n")
            (art / "subgraph_0_tidl_net.bin").write_bytes(b"\0" * 16)
            print("Final number of subgraphs created are : 1, - Offloaded Nodes - 2, Total Nodes - 2", flush=True)

        def get_inputs(self):
            return [types.SimpleNamespace(name="imu")]

        def run(self, _out, feed):
            fed.append((self.opts, feed["imu"].copy()))

    return types.SimpleNamespace(SessionOptions=lambda: None, InferenceSession=Sess, __version__="fake",
                                 get_available_providers=lambda: ["TIDLCompilationProvider"])


@pytest.mark.parametrize("batch", [1, 8])
def test_compile_tidl_feeds_calibration_and_keeps_batch1_report_keys(tmp_path, monkeypatch, batch):
    tiny_onnx(tmp_path / "m.onnx", batch)
    calib = np.random.default_rng(3).standard_normal((40, 6, 1, 128)).astype(np.float32)
    np.save(tmp_path / "calib.npy", calib)
    (tmp_path / "tools").mkdir()
    fed = []
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort(fed))
    monkeypatch.setenv("TIDL_TOOLS_PATH", str(tmp_path / "tools"))
    monkeypatch.chdir(tmp_path)
    argv = ["compile_tidl.py", "--onnx", str(tmp_path / "m.onnx"), "--out-dir", str(tmp_path / "out"),
            "--calib-npy", str(tmp_path / "calib.npy"), "--frames", "16"]
    if batch != 1:
        argv += ["--batch", str(batch)]
    monkeypatch.setattr(sys, "argv", argv)
    assert ct.main() == 0
    rep = json.loads((tmp_path / "out" / "compile_report.json").read_text())
    want = [calib[i:i + 1] for i in range(16)] if batch == 1 else [calib[i * 8:(i + 1) * 8] for i in range(5)]
    assert len(fed) == len(want) and all(np.array_equal(x, w) for (_, x), w in zip(fed, want))
    assert fed[0][0]["advanced_options:calibration_frames"] == len(want)
    assert rep["success"] is True and rep["subgraphs"] == 1
    if batch == 1:  # historical schema, nothing added
        assert set(rep) == HISTORICAL_REPORT_KEYS and set(rep["calibration"]) == {"source", "frames_used", "available"}
    else:
        assert set(rep) == HISTORICAL_REPORT_KEYS | {"batch", "input_shape"}
        assert rep["batch"] == 8 and rep["calibration"]["windows_used"] == 40
        assert rep["calibration"]["tensor_shape"] == [8, 6, 1, 128]


def test_compile_tidl_refuses_batch_that_does_not_match_the_onnx(tmp_path, monkeypatch):
    tiny_onnx(tmp_path / "m.onnx", 8)
    np.save(tmp_path / "calib.npy", np.zeros((16, 6, 1, 128), np.float32))
    (tmp_path / "tools").mkdir()
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort([]))
    monkeypatch.setenv("TIDL_TOOLS_PATH", str(tmp_path / "tools"))
    monkeypatch.setattr(sys, "argv", ["compile_tidl.py", "--onnx", str(tmp_path / "m.onnx"), "--out-dir",
                                      str(tmp_path / "out"), "--calib-npy", str(tmp_path / "calib.npy")])
    with pytest.raises(SystemExit, match="batch dimension is 8"):
        ct.main()


# ------------------------------------------------------------------------------------------ grid
def test_grid_is_the_preregistered_12_probes_and_macs_match_the_model_family():
    g = sg.grid_spec()
    assert [v["id"] for v in g] == [f"w{m}_b{b}" for m in (1, 2, 4, 8) for b in (1, 8, 32)]
    assert {v["seed"] for v in g} == {20261216, 20261217, 20261219, 20261223}
    assert [v["macs_per_window"] for v in g if v["batch"] == 1] == [446656, 1614208, 6112000, 23758336]
    torch = pytest.importorskip("torch")  # noqa: F841
    from training.tinymotionnet import TinyMotionNet, count_macs

    for w in ((16, 32, 64), (24, 48, 96), (128, 256, 512)):
        assert sg.macs_per_window(w) == count_macs(TinyMotionNet(3, widths=w))


def test_container_script_keeps_going_after_a_failed_compile():
    s = sg.container_script(sg.grid_spec([1], [1, 8]), 64, 900)
    assert s.count("compile_tidl.py") == 2 and "--batch 8" in s and "set -e" not in s
    assert "echo $? > /work/out/w1_b8.rc" in s and "timeout 900" in s


def test_compile_provenance_hashes_calibration_and_copied_scripts(tmp_path):
    calib = tmp_path / "train_calib.npy"
    np.save(calib, np.zeros((2, 6, 1, 128), np.float32))
    prov = sg.compile_provenance(calib)
    assert prov["kalibrasyon"] == sha(calib) and prov["kalibrasyon_adi"] == "train_calib.npy"
    tdir = ROOT / "training" / "tidl"
    for name in ("compile_tidl.py", "scaling_grid.py", "Dockerfile"):
        assert prov[name] == sha(tdir / name)
    assert str(tmp_path) not in json.dumps(prov)


# ------------------------------------------------------------------------------------------ output agreement
def test_output_agreement_flags_slot_dependent_batch_outputs():
    rng = np.random.default_rng(0)
    ref = rng.standard_normal((16, 3))
    same = sg.output_agreement(ref, ref + 0.001, 8)
    assert same["argmax_agreement"] == 1.0 and same["slot_order_match"] == 1.0
    assert len(same["slot_max_abs_diff"]) == 8 and same["max_abs_diff"] == pytest.approx(0.001)
    assert same["same_window_mean_diff"] < same["other_window_mean_diff"]
    # rows swapped inside each call: slot order check fails, per-slot differences show it
    swapped = np.concatenate([np.roll(ref[i:i + 8], 1, axis=0) for i in (0, 8)])
    bad = sg.output_agreement(ref, swapped, 8)
    assert bad["slot_order_match"] == 0.0 and bad["same_window_mean_diff"] > bad["other_window_mean_diff"]
    one = sg.output_agreement(ref, ref, 1)
    assert "slot_order_match" not in one and one["max_abs_diff"] == 0.0 and len(one["slot_max_abs_diff"]) == 1


def test_output_check_on_a_cpu_stand_in_session(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    d = _probe_dir(tmp_path, "w1_b8", 1, 8)
    sess = ort.InferenceSession(str(d / "model.onnx"), providers=["CPUExecutionProvider"])
    r = tp.output_check(sess, d / "model.onnx", "imu", [8, 6, 1, 128])
    assert r["batch"] == 8 and r["max_abs_diff"] == 0.0 and r["slot_shift_max_abs_diff"] < 1e-6
    assert r["argmax_agreement"] == 1.0 and "kararına girmez" in r["not"]


# ------------------------------------------------------------------------------------------ bundle
def test_bundle_is_reproducible_and_records_failed_compiles(tmp_path):
    pytest.importorskip("onnx")
    work = fake_work(tmp_path)
    m1 = sg.build_bundle(work, tmp_path / "bench")
    m2 = sg.build_bundle(work, tmp_path / "bench2")
    assert m1["paket_sha256"] == m2["paket_sha256"]
    files = m1["dosyalar"]
    assert "variants/w1_b1/artifacts/subgraph_0_tidl_net.bin" in files
    assert not any("tempDir" in f for f in files)  # debug files never travel
    assert "variants/w2_b1/model.onnx" in files and not any(f.startswith("variants/w2_b1/artifacts") for f in files)
    with tarfile.open(work / "bundle" / "tidl_scaling_bundle.tar.gz") as tf:
        assert all(m.mtime == 0 and not m.name.startswith("/") for m in tf.getmembers())
        probe = json.loads(tf.extractfile("tidl_scaling_bundle/variants/w2_b1/probe.json").read())
    assert probe["compile"]["success"] is False and probe["compile"]["rc"] == 134 and probe["tidl_files"] == {}
    s = {r["id"]: r for r in json.loads((tmp_path / "bench" / "derleme_ozeti.json").read_text())["varyantlar"]}
    assert s["w1_b1"]["full_offload"] is True and s["w1_b1"]["net_bin_bytes"] == 30  # tempDir copy not counted
    assert s["w2_b1"]["success"] is False and s["w2_b1"]["log_tail"][-1] == "ERROR: boom"
    hata = json.loads((tmp_path / "bench" / "derleme" / "w2_b1" / "derleme_hatasi.json").read_text())
    assert hata["rc"] == 134
    assert "BAŞARISIZ (kod 134)" in (tmp_path / "bench" / "derleme_ozeti.md").read_text()


def test_batch1_check_separates_tidl_nondeterminism_from_report_changes(tmp_path):
    def run(name, net, extra=None, ms=1.0):
        d = tmp_path / name / "artifacts"
        d.mkdir(parents=True)
        (d / "a.txt").write_text("same")
        (d / "subgraph_0_tidl_net.bin").write_bytes(net)
        rep = {"success": True, "timings_s": {"total_compile": ms},
               "artifacts": [{"path": "a.txt", "bytes": 4, "sha256": sha(d / "a.txt")},
                             {"path": "subgraph_0_tidl_net.bin", "bytes": len(net), "sha256": sha(d.parent / "artifacts" / "subgraph_0_tidl_net.bin")}]}
        rep.update(extra or {})
        (d.parent / "compile_report.json").write_text(json.dumps(rep))
        return d.parent

    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"extra": {"tidl": {"files": {"a.txt": sha(run("o1", b"\1\2\3") / "artifacts" / "a.txt")}}}}))
    o2, new = run("o2", b"\1\5\3", ms=2.0), run("new", b"\7\2\3", ms=3.0)
    r = sg.batch1_check([tmp_path / "o1", o2], new, man)
    assert r["sonuc"] is True and r["iki_eski_calistirma_arasinda_degisen_dosyalar"] == ["subgraph_0_tidl_net.bin"]
    assert r["farkli_bayt"] == {"subgraph_0_tidl_net.bin: eski1-eski2": 1, "subgraph_0_tidl_net.bin: eski1-yeni": 1}
    assert r["manifest_ile_ayni"]["a.txt"] == {"calistirma_1": True, "calistirma_2": True, "calistirma_3": True}
    bad = run("bad", b"\1\2\3", extra={"batch": 1})
    assert sg.batch1_check([tmp_path / "o1", o2], bad, man)["sonuc"] is False  # a new report key is a change


# ------------------------------------------------------------------------------------------ crossover rule
def _row(vid, m, b, tidl, cpu, full=True, tur="sonda"):
    pw = {}
    if tidl is not None:
        pw["tidl"] = {"bosta": {"p50_ms": tidl, "p99_ms": tidl * 2, "process_cpu_ms": tidl / 2}}
    if cpu is not None:
        pw["cpu"] = {"bosta": {"p50_ms": cpu, "p99_ms": cpu * 2, "process_cpu_ms": cpu}}
    return {"id": vid, "tur": tur, "width_mult": m, "batch": b, "macs_per_window": sg.macs_per_window([16 * m, 32 * m, 64 * m]),
            "derleme": {"success": True, "nodes_delegated": 11 if full else 9, "nodes_total": 11},
            "arka_uclar": {}, "pencere_basina": pw}


def test_crossover_rule_first_mac_and_smallest_batch_strictly_below_cpu():
    perf = {"varyantlar": [
        _row("anchor", 1.5, 1, 0.1, 9.0, tur="model"),  # never part of the rule
        _row("w1_b1", 1, 1, 1.2, 0.9), _row("w1_b8", 1, 8, 0.9, 0.9),  # equal is not a win
        _row("w2_b1", 2, 1, 2.0, 1.9), _row("w2_b8", 2, 8, 0.5, 1.8),
        _row("w4_b1", 4, 1, 3.0, 6.0), _row("w8_b1", 8, 1, 1.0, 25.0, full=False),  # partial: excluded
        _row("w8_b8", 8, 8, None, 20.0)]}  # TIDL not measured: excluded
    rows = sg.report_rows(perf)
    k = sg.crossover(rows, "bosta")
    assert k["sonuc"] == "kesişim var" and k["kazanan"] == ["w2_b8", "w4_b1"]
    assert k["mac_kesisimi_batch1"] == {"id": "w4_b1", "macs_per_window": 6112000}
    assert k["batch_kesisimi"] == {"x1": None, "x2": 8, "x4": 1}
    assert k["disarida_kalan"] == ["w8_b1", "w8_b8"] and k["uygun_sonda"] == 5 and k["toplam_sonda"] == 7
    assert rows[1]["bosta"]["oran_p50"] == pytest.approx(1.2 / 0.9)


def test_crossover_lists_a_broken_probe_folder_as_excluded():
    """A variant-loop error record has no 'tur': it must still count as an excluded probe, never vanish."""
    broken = {"id": "w4_b8", "dizin": "w4_b8", "durum": "hata", "neden": "ValueError: bad probe.json"}
    rows = sg.report_rows({"varyantlar": [_row("anchor", 1.5, 1, 0.1, 9.0, tur="model"),
                                          _row("w1_b1", 1, 1, 2.0, 1.0), broken]})
    k = sg.crossover(rows)
    assert k["sonuc"] == "bu ızgarada kesişim yok" and k["disarida_kalan"] == ["w4_b8"]
    assert k["uygun_sonda"] == 1 and k["toplam_sonda"] == 2
    assert "(uygun sonda 1/2)" in sg.report_markdown({"kaynak": "p.json", "satirlar": rows, "kesisim": {
        "birincil_bosta": k, "ikincil_yuk_altinda": sg.crossover(rows, "yuk_altinda")}})


def test_crossover_rule_reports_no_crossover_and_no_measurement():
    lose = sg.report_rows({"varyantlar": [_row("w1_b1", 1, 1, 2.0, 1.0), _row("w1_b8", 1, 8, 1.0, 1.0)]})
    assert sg.crossover(lose)["sonuc"] == "bu ızgarada kesişim yok"
    none = sg.report_rows({"varyantlar": [_row("w1_b1", 1, 1, None, 1.0)]})
    assert sg.crossover(none)["sonuc"].startswith("ölçüm yok")


def test_report_writes_summary_and_never_claims_without_o1_tidl(tmp_path):
    perf = {"o1_tidl_olcumu": False, "ortam": {"kuru_calistirma": True}, "sure_s": 3.0,
            "varyantlar": [_row("w1_b1", 1, 1, 0.5, 1.0), _row("w2_b1", 2, 1, 1.0, 2.0)]}
    perf["varyantlar"][1]["arka_uclar"] = {"tidl": {"durum": "olculdu", "cikti_denetimi": {
        "max_abs_diff": 0.5, "max_abs_diff_rel_to_logit_range": 0.9, "argmax_agreement": 0.25,
        "slot_shift_max_abs_diff": 0.7, "slot_max_abs_diff": [0.1]}}}
    (tmp_path / "p.json").write_text(json.dumps(perf))
    res = sg.write_report(tmp_path / "p.json", tmp_path / "o")
    md = (tmp_path / "o" / "OZET.md").read_text()
    assert "kesişim iddiası yapılmaz" in md and res["uyari"] and "w1_b1" in md
    assert "| w2_b1 | 1 | 0.5000 | 0.900 | 0.250 | 0.7000 |" in md and "kararına girmez" in md
    assert res["satirlar"][1]["cikti_denetimi"]["argmax_agreement"] == 0.25 and "cikti_denetimi" not in res["satirlar"][0]
    assert json.loads((tmp_path / "o" / "olcekleme_ozeti.json").read_text())["kesisim"]["birincil_bosta"]["kazanan"] == ["w1_b1", "w2_b1"]
    try:
        import matplotlib  # noqa: F401
        assert (tmp_path / "o" / "oran_grafigi.png").stat().st_size > 1000
    except ImportError:
        assert "matplotlib yok" in res["grafik"]


# ------------------------------------------------------------------------------------------ tidl_perf
def test_budget_iterations_and_budgeted_timing_keys():
    assert tp.budget_iterations(0.01, 1.0, 20, 2000) == 100
    assert tp.budget_iterations(1.0, 1.0, 20, 2000) == 20 and tp.budget_iterations(1e-6, 1.0, 20, 2000) == 2000
    plain = tp.timed_runs(lambda: None, 30, 2)
    assert plain["n"] == 30 and "butce_s" not in plain  # fixed-count schema unchanged
    b = tp.timed_runs(lambda: None, 50, 5, budget_s=0.2, min_iterations=10)
    assert 10 <= b["n"] <= 50 and b["butce_s"] == 0.2 and b["isinma_cagrisi"] >= 1


def _probe_dir(root: Path, vid: str, m: int, b: int, ok: bool = True) -> Path:
    d = root / vid
    (d / "artifacts").mkdir(parents=True)
    tiny_onnx(d / "model.onnx", b, seed=m)
    (d / "artifacts" / "allowedNode.txt").write_text("1\n2\n0 1\n")
    probe = {"id": vid, "width_mult": m, "widths": [16 * m, 32 * m, 64 * m], "batch": b,
             "macs_per_window": sg.macs_per_window([16 * m, 32 * m, 64 * m]), "onnx_file": "model.onnx",
             "onnx_sha256": sha(d / "model.onnx"), "input_name": "imu", "input_shape": [b, 6, 1, 128],
             "tidl_artifacts_dir": "artifacts", "tidl_files": {"allowedNode.txt": sha(d / "artifacts" / "allowedNode.txt")},
             "compile": {"success": ok, "full_offload": ok, "subgraphs": 1 if ok else None,
                         "nodes_delegated": 2 if ok else None, "nodes_total": 2 if ok else None, "rc": 0 if ok else 1}}
    (d / "probe.json").write_text(json.dumps(probe))
    return d


def test_expand_model_dirs_orders_probes_by_width_then_batch(tmp_path):
    pytest.importorskip("onnx")
    for vid, m, b in (("w2_b1", 2, 1), ("w1_b32", 1, 32), ("w1_b8", 1, 8), ("w1_b1", 1, 1)):
        _probe_dir(tmp_path / "v", vid, m, b)
    (tmp_path / "v" / "junk").mkdir()
    got = tp.expand_model_dirs([str(ROOT / "model"), str(tmp_path / "v")])
    assert [d.name for d in got] == ["model", "w1_b1", "w1_b8", "w1_b32", "w2_b1"]
    assert tp.variant_kind(got[0]) == "model" and tp.variant_kind(got[1]) == "sonda"


def test_variant_loop_dry_run_measures_cpu_per_window_and_skips_tidl(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    monkeypatch.setenv("TINY_AERO_DRY_RUN", "1")
    _probe_dir(tmp_path / "v", "w1_b1", 1, 1)
    _probe_dir(tmp_path / "v", "w1_b8", 1, 8)
    out = tmp_path / "s.json"
    rc = tp.main(["--out", str(out), "--model-dir", str(tmp_path / "v"), "--time-budget-s", "0.4",
                  "--min-iterations", "5", "--iterations", "200", "--warmup", "3", "--load-procs", "1", "--no-profile"])
    assert rc == 0
    d = json.loads(out.read_text())
    assert d["kip"] == "varyant_dongusu" and d["tamamlandi"] is True and d["o1_tidl_olcumu"] is False
    assert "DEĞİLDİR" in d["uyari"] and d["ayarlar"]["time_budget_s"] == 0.4
    v8 = d["varyantlar"][1]
    assert v8["id"] == "w1_b8" and v8["batch"] == 8 and v8["dizin"] == "w1_b8"
    assert v8["arka_uclar"]["tidl"]["durum"] == "atlandı"
    c = v8["arka_uclar"]["cpu"]
    assert c["durum"] == "olculdu" and c["bosta"]["butce_s"] == 0.4 and c["yuk"]["surec"] == 1
    assert v8["pencere_basina"]["cpu"]["bosta"]["p50_ms"] == pytest.approx(c["bosta"]["p50_ms"] / 8)
    assert v8["pencere_basina"]["cpu"]["yuk_altinda"]["process_cpu_ms"] == pytest.approx(
        c["yuk_altinda"]["process_cpu_ms_per_run"] / 8)
    assert "karsilastirma" not in v8 and str(tmp_path) not in out.read_text()


def test_probe_tidl_status_without_dry_run(tmp_path, monkeypatch):
    """On a PC without the TIDL provider: a failed compile is 'derlenmedi', a compiled probe 'yok'; a modified
    ONNX is an error before anything runs."""
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    if "TIDLExecutionProvider" in ort.get_available_providers():
        pytest.skip("TIDL present")
    monkeypatch.delenv("TINY_AERO_DRY_RUN", raising=False)
    ok, bad = _probe_dir(tmp_path, "w1_b1", 1, 1), _probe_dir(tmp_path, "w2_b1", 2, 1, ok=False)
    assert tp.open_probe(bad, "tidl")[1]["durum"] == "derlenmedi"
    assert tp.open_probe(ok, "tidl")[1]["durum"] == "yok"
    sess, info = tp.open_probe(ok, "cpu")
    assert sess is not None and info["providers"] == ["CPUExecutionProvider"]
    (ok / "model.onnx").write_bytes((ok / "model.onnx").read_bytes() + b"x")
    assert tp.open_probe(ok, "cpu")[1]["durum"] == "hata"


def test_variant_child_timeout_becomes_an_error_record(tmp_path):
    pytest.importorskip("onnx")
    d = _probe_dir(tmp_path, "w1_b1", 1, 1)
    a = types.SimpleNamespace(iterations=10, warmup=1, load_procs=0, profile_runs=0, probe_timeout=5.0,
                              min_iterations=5, time_budget_s=None, variant_timeout=0.05)
    r = tp.run_child(d, "cpu", a, lambda _m: None)
    assert r["durum"] == "hata" and "bitmedi" in r["neden"]


# ------------------------------------------------------------------------------------------ session script
def _run(tmp_path, *args, timeout=300, **extra):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(home),
           "TMPDIR": str(tmp_path), "TINY_AERO_DRY_RUN": "1", "TINY_AERO_BOARD_OUT": str(tmp_path / "out"),
           "TINY_AERO_PYTHON": sys.executable, "TERM": "dumb"}
    env.update(extra)
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, env=env, timeout=timeout)


def _bundle(tmp_path):
    work = fake_work(tmp_path)
    m = sg.build_bundle(work, tmp_path / "bench")
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    tgz = home / "tidl_scaling_bundle.tar.gz"
    tgz.write_bytes((work / "bundle" / "tidl_scaling_bundle.tar.gz").read_bytes())
    return tgz, tmp_path / "bench" / "bundle_manifest.json", m


def test_session_script_parses_help_and_plan_without_bundle(tmp_path):
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    r = _run(tmp_path, "--help")
    assert r.returncode == 0
    for flag in ("--bundle", "--budget-s", "--no-anchor", "--keep-bundle", "--plan", "scp", "remote_session.sh --setup",
                 "TINY_AERO_DRY_RUN", "/boot"):
        assert flag in r.stdout, flag
    p = _run(tmp_path, "--plan")
    assert p.returncode == 0 and "12 sonda + 1 çapa = 13" in p.stdout and "1170 s" in p.stdout
    assert "tahmin" in p.stdout and "7800 s" in p.stdout  # estimate; the hard ceiling is the child timeout
    assert _run(tmp_path, "--budget-s", "1").returncode == 2 and _run(tmp_path, "--nope").returncode == 2


def test_session_script_dry_run_end_to_end_cleans_up(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    tgz, man, m = _bundle(tmp_path)
    r = _run(tmp_path, "--budget-s", "2", TINY_AERO_SCALING_MANIFEST=str(man))
    assert r.returncode == 0, r.stdout + r.stderr
    out = tmp_path / "out" / "tidl_olcekleme"
    perf = json.loads((out / "olcekleme_perf.json").read_text())
    assert [v["id"] for v in perf["varyantlar"]][1:] == ["w1_b1", "w1_b8", "w2_b1"]  # anchor first
    assert perf["varyantlar"][0]["tur"] == "model" and perf["o1_tidl_olcumu"] is False
    assert all(v["arka_uclar"]["cpu"]["durum"] == "olculdu" for v in perf["varyantlar"])
    oturum = json.loads((out / "oturum.json").read_text())
    assert oturum["kuru_calistirma"] is True and oturum["varyant_sayisi"] == 4 and oturum["butce_s"] == 2
    assert oturum["sure_s"]["toplam"] <= oturum["planlanan_olcum_tahmini_s"] + 60
    assert json.loads((out / "paket_denetimi.json").read_text())["paket_tutuyor"] is True
    assert "kesişim iddiası yapılmaz" in (out / "OZET.md").read_text()
    assert not tgz.exists() and "paket silindi" in r.stdout  # bundle removed after a successful run
    assert not list(tmp_path.glob("tiny-aero-olcekleme.*"))  # extracted copy removed
    for f in out.rglob("*"):
        if f.is_file() and f.suffix in (".json", ".txt", ".md"):
            t = f.read_text()
            assert str(tmp_path) not in t and str(ROOT) not in t, f


def test_session_script_refuses_a_modified_bundle(tmp_path):
    pytest.importorskip("onnx")
    tgz, man, _ = _bundle(tmp_path)
    raw = gzip.decompress(tgz.read_bytes())
    tgz.write_bytes(gzip.compress(raw + b"\0" * 512))
    r = _run(tmp_path, "--keep-bundle", TINY_AERO_SCALING_MANIFEST=str(man))
    assert r.returncode == 3 and "SHA256" in r.stdout
    out = tmp_path / "out" / "tidl_olcekleme"
    assert not (out / "olcekleme_perf.json").exists()
    assert json.loads((out / "paket_denetimi.json").read_text())["paket_tutuyor"] is False
    assert tgz.exists()  # --keep-bundle


def test_session_script_keeps_the_bundle_after_a_failure_and_never_wipes_an_earlier_result(tmp_path):
    pytest.importorskip("onnx")
    tgz, man, _ = _bundle(tmp_path)
    raw = gzip.decompress(tgz.read_bytes())
    tgz.write_bytes(gzip.compress(raw + b"\0" * 512))
    out = tmp_path / "out" / "tidl_olcekleme"
    out.mkdir(parents=True)
    (out / "olcekleme_perf.json").write_text("{}")  # an earlier run of the same day
    r = _run(tmp_path, TINY_AERO_SCALING_MANIFEST=str(man))
    assert r.returncode == 3 and "paket duruyor" in r.stdout
    assert tgz.exists()  # a failed run keeps the bundle for a retry, even without --keep-bundle
    prev = [d for d in (tmp_path / "out").iterdir() if d.name.startswith("tidl_olcekleme_onceki_")]
    assert len(prev) == 1 and (prev[0] / "olcekleme_perf.json").read_text() == "{}"
    assert not list(tmp_path.glob("tiny-aero-olcekleme.*"))
