"""ADR-0026 (wide model that could justify the accelerator): training/wide_model.py rules A/C and the board
bundle, scripts/wide_model_check.py (rule D) and scripts/board_wide_model_check.sh as a dry run.

Nothing here trains, needs TIDL, a board, root or the network; the test split is never read."""

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "board_wide_model_check.sh"
sys.path.insert(0, str(ROOT / "scripts"))

import wide_model_check as wc  # noqa: E402
from training import run_experiments as rx  # noqa: E402
from training import wide_model as wm  # noqa: E402
from training.make_val_emul import PER_CLASS, SEED  # noqa: E402


# ------------------------------------------------------------------------------------------ helpers
def _run_json(d: Path, f1: float, macs: int = 100) -> None:
    d.mkdir(parents=True)
    d.joinpath("run.json").write_text(json.dumps({
        "val": {"macro_f1": f1}, "macs": macs, "params": 10, "best_epoch": 5, "train_seconds": 1.0,
        "checkpoint_sha256": "c", "dataset_sha256": {"train": "t", "val": "v"}}))


def _fake_runs(tmp_path: Path, table):
    """table: {exp: [(f1, flip, rot), ...] for seeds 1..3} -> runs dir + robustness.json."""
    runs = tmp_path / "runs"
    rob = {}
    for exp, rows in table.items():
        for s, (f1, flip, rot) in enumerate(rows, 1):
            _run_json(runs / f"{exp}_s{s}", f1)
            rob[f"{exp}_s{s}"] = {"flip180x_macro_f1": flip, "rot_random_macro_f1": rot}
    (runs / "robustness.json").write_text(json.dumps(rob))
    return runs


def tiny_onnx(path: Path, seed: int = 0) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    w = np.random.default_rng(seed).standard_normal((768, 3)).astype(np.float32)
    g = helper.make_graph(
        [helper.make_node("Flatten", ["imu"], ["f"], axis=1), helper.make_node("Gemm", ["f", "W"], ["logits"])],
        "m", [helper.make_tensor_value_info("imu", TensorProto.FLOAT, [1, 6, 1, 128])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 3])],
        initializer=[numpy_helper.from_array(w, "W")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 11)])
    m.ir_version = 6
    onnx.save(m, str(path))


def tiny_model_dir(d: Path, version: str, seed: int = 0) -> Path:
    from tiny_aero.contracts import CHANNELS, ModelManifest

    d.mkdir(parents=True)
    tiny_onnx(d / "tinymotionnet.onnx", seed)
    ModelManifest(model_version=version, onnx_file="tinymotionnet.onnx",
                  onnx_sha256=hashlib.sha256((d / "tinymotionnet.onnx").read_bytes()).hexdigest(),
                  classes=["normal", "abnormal_vibration", "impact_or_shock"], sample_rate_hz=375.0, window=128,
                  channels=list(CHANNELS), norm_mean=[0.0] * 6, norm_std=[1.0] * 6, tidl_artifacts_dir=None,
                  accel_dc_removal=True).save(d / "manifest.json")
    return d


def _fake_val(path: Path, n_per=120):
    rng = np.random.default_rng(5)
    y = np.repeat(np.arange(3), n_per)
    rng.shuffle(y)
    x = rng.standard_normal((len(y), 128, 6)).astype(np.float32)
    np.savez(path, x=x, y=y)
    return x, y


# ------------------------------------------------------------------------------------------ experiments
def test_candidates_are_e08yfw_with_only_the_widths_changed():
    base = [o for o in rx.EXPERIMENTS["E08yfw"][1] if not o.startswith("model.widths")]
    for exp, widths in (("E09w2", "[32,64,128]"), ("E09w4", "[64,128,256]")):
        ovs = rx.EXPERIMENTS[exp][1]
        assert [o for o in ovs if not o.startswith("model.widths")] == base
        assert f"model.widths={widths}" in ovs
    assert wm.CANDIDATES == ("E09w2", "E09w4")


def test_candidate_macs_are_in_selection_order():
    from training.tinymotionnet import TinyMotionNet, count_macs

    macs = [count_macs(TinyMotionNet(3, widths=w), 128) for w in ([32, 64, 128], [64, 128, 256])]
    assert macs == [1614208, 6112000]


# ------------------------------------------------------------------------------------------ rule A
def test_reference_thresholds_and_rule_a(tmp_path):
    runs = _fake_runs(tmp_path, {
        "E08yfw": [(0.90, 0.90, 0.70), (0.92, 0.92, 0.74), (0.91, 0.91, 0.72)],
        "E09w2": [(0.91, 0.90, 0.72), (0.92, 0.90, 0.72), (0.91, 0.91, 0.72)],   # passes (A)
        "E09w4": [(0.95, 0.95, 0.60), (0.95, 0.95, 0.60), (0.95, 0.95, 0.60)]})  # rot_random too low
    out = tmp_path / "ref.json"
    assert wm.main(["reference", "--runs", str(runs), "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    thr = doc["esikler"]
    assert thr["val_macro_f1_mean_min"] == pytest.approx(0.91)
    assert thr["flip180x_macro_f1_mean_min"] == pytest.approx(0.90)
    assert thr["rot_random_macro_f1_mean_min"] == pytest.approx(0.71)
    rob = json.loads((runs / "robustness.json").read_text())
    a2 = wm.rule_a(wm.seed_table(runs, "E09w2", rob), thr)
    a4 = wm.rule_a(wm.seed_table(runs, "E09w4", rob), thr)
    assert a2["gecti"] is True
    assert a4["gecti"] is False and a4["kontroller"]["rot_random_macro_f1"]["gecti"] is False
    assert wm.seed_table(runs, "E09w2", rob)["best_val_seed"] == 2


def test_rule_a_fails_on_missing_robustness(tmp_path):
    runs = _fake_runs(tmp_path, {"E09w2": [(0.99, 0.99, 0.99)] * 3})
    tab = wm.seed_table(runs, "E09w2", {})
    thr = {"val_macro_f1_mean_min": 0.5, "flip180x_macro_f1_mean_min": 0.5, "rot_random_macro_f1_mean_min": 0.5}
    assert wm.rule_a(tab, thr)["gecti"] is False


def test_rule_a_mean_equal_to_reference_passes():
    thr = {"val_macro_f1_mean_min": 0.918553510686167, "flip180x_macro_f1_mean_min": 0.9,
           "rot_random_macro_f1_mean_min": 0.7}
    cand = {"val_macro_f1_mean": 0.918553510686167, "flip180x_macro_f1_mean": 0.9, "rot_random_macro_f1_mean": 0.7}
    assert wm.rule_a(cand, thr)["gecti"] is True


def test_committed_reference_matches_the_preregistered_numbers():
    doc = json.loads((wm.BENCH / "referans_e08yfw.json").read_text())
    assert [r["seed"] for r in doc["referans"]["seeds"]] == [1, 2, 3]
    assert round(doc["referans"]["val_macro_f1_mean"], 4) == 0.9186
    assert round(doc["esikler"]["flip180x_macro_f1_mean_min"], 4) == 0.9041
    assert round(doc["esikler"]["rot_random_macro_f1_mean_min"], 4) == 0.7334


# ------------------------------------------------------------------------------------------ rule C / selection
GOOD_COMPILE = {"subgraphs": 1, "nodes_delegated": 11, "nodes_total": 11, "not_delegated_nodes": []}
GOOD_EMU = {"n": 258, "argmax_agreement": 0.995, "ep_offload": {"subgraphs": 1, "offloaded": 11, "total": 11}}


@pytest.mark.parametrize("comp,emu,ok", [
    (GOOD_COMPILE, GOOD_EMU, True),
    (GOOD_COMPILE, {**GOOD_EMU, "argmax_agreement": 0.99}, True),          # threshold inclusive
    (GOOD_COMPILE, {**GOOD_EMU, "argmax_agreement": 0.9899}, False),
    ({**GOOD_COMPILE, "subgraphs": 2}, GOOD_EMU, False),
    ({**GOOD_COMPILE, "nodes_delegated": 10}, GOOD_EMU, False),
    ({**GOOD_COMPILE, "not_delegated_nodes": ["Gemm"]}, GOOD_EMU, False),
    (GOOD_COMPILE, {**GOOD_EMU, "ep_offload": None}, False),
    (None, GOOD_EMU, False),
])
def test_rule_c(comp, emu, ok):
    assert wm.rule_c(comp, emu)["gecti"] is ok


def test_selection_prefers_fewer_macs_and_needs_a_and_c():
    p = {"A": {"gecti": True}, "C": {"gecti": True}}
    f = {"A": {"gecti": True}, "C": {"gecti": False}}
    assert wm.select({"E09w2": p, "E09w4": p}) == "E09w2"
    assert wm.select({"E09w2": f, "E09w4": p}) == "E09w4"
    assert wm.select({"E09w2": f, "E09w4": {"A": {"gecti": False}, "C": {"gecti": True}}}) is None


def test_evaluate_end_to_end(tmp_path):
    runs = _fake_runs(tmp_path, {
        "E08yfw": [(0.90, 0.90, 0.70)] * 3, "E09w2": [(0.91, 0.90, 0.70)] * 3, "E09w4": [(0.95, 0.95, 0.75)] * 3})
    ref = tmp_path / "ref.json"
    wm.main(["reference", "--runs", str(runs), "--out", str(ref)])
    c2, c4 = tmp_path / "c2", tmp_path / "c4"
    for c, agree in ((c2, 0.95), (c4, 1.0)):
        c.mkdir()
        (c / "compile_report.json").write_text(json.dumps(GOOD_COMPILE))
        (c / "emulate_report.json").write_text(json.dumps({**GOOD_EMU, "argmax_agreement": agree}))
    out = tmp_path / "karar.json"
    wm.main(["evaluate", "--runs", str(runs), "--robustness", str(runs / "robustness.json"), "--reference", str(ref),
             "--compile", f"E09w2={c2}", "--compile", f"E09w4={c4}", "--out", str(out)])
    k = json.loads(out.read_text())
    assert k["adaylar"]["E09w2"]["C"]["gecti"] is False and k["secilen"] == "E09w4"
    assert k["adaylar"]["E09w4"]["B"]["durum"] == "koşulmadı"


# ------------------------------------------------------------------------------------------ bundle
def test_val_windows_are_the_val_emul_selection(tmp_path):
    x, y = _fake_val(tmp_path / "val.npz")
    xw, yw, idx = wm.val_windows(tmp_path / "val.npz")
    rng = np.random.default_rng(SEED)
    ref = np.concatenate([rng.choice(np.where(y == k)[0], PER_CLASS, replace=False) for k in range(3)])
    assert np.array_equal(idx, ref) and len(yw) == 3 * PER_CLASS == 258
    assert np.array_equal(xw, x[idx]) and np.bincount(yw).tolist() == [86, 86, 86]


def test_bundle_is_deterministic_and_lists_every_file(tmp_path):
    x, y = _fake_val(tmp_path / "val.npz")
    m = tiny_model_dir(tmp_path / "cand", "cand-v1")
    xw, yw, _ = wm.val_windows(tmp_path / "val.npz")
    a = wm.build_bundle({"cand": m}, xw, yw, tmp_path / "a", "n", "cand")
    b = wm.build_bundle({"cand": m}, xw, yw, tmp_path / "b", "n", "cand")
    assert a["paket_sha256"] == b["paket_sha256"] and a["aday"] == "cand"
    assert set(a["dosyalar"]) == {"models/cand/manifest.json", "models/cand/tinymotionnet.onnx",
                                  "val_windows.npy", "val_labels.npy"}
    with pytest.raises(ValueError):
        wm.build_bundle({"cand": m}, xw, yw, tmp_path / "c", "n", "other")


# ------------------------------------------------------------------------------------------ rule D (board side)
def test_agreement_metrics():
    ref = np.array([[2.0, 0, 0], [0, 2.0, 0], [0, 0, 2.0], [1.0, 0, 0]])
    out = ref.copy()
    out[3] = [0, 1.0, 0]
    r = wc.agreement(ref, out, np.array([0, 1, 2, 0]))
    assert r["argmax_agreement"] == 0.75 and r["max_abs_diff"] == 1.0
    assert r["dogruluk_cpu"] == 1.0 and r["dogruluk_tidl"] == 0.75 and r["sinif_basina_uyum"][0] == 0.5


def _perf(tidl, cpu, o1=True, vid="cand-v1"):
    def b(p):
        return {"durum": "olculdu", "bosta": {"p50_ms": p}} if p is not None else {"durum": "atlandı"}
    return {"o1_tidl_olcumu": o1, "varyantlar": [{"id": "jury", "arka_uclar": {"tidl": b(1.2), "cpu": b(0.9)}},
                                                  {"id": vid, "arka_uclar": {"tidl": b(tidl), "cpu": b(cpu)}}]}


@pytest.mark.parametrize("perf,agree,valid,ok", [
    (_perf(0.94, 1.32), {"o1_tidl_olcumu": True, "uyum": {"argmax_agreement": 0.99, "n": 258}}, True, True),
    (_perf(0.94, 1.32), {"o1_tidl_olcumu": True, "uyum": {"argmax_agreement": 0.98, "n": 258}}, True, True),
    (_perf(0.94, 1.32), {"o1_tidl_olcumu": True, "uyum": {"argmax_agreement": 0.97, "n": 258}}, True, False),
    (_perf(1.32, 1.32), {"o1_tidl_olcumu": True, "uyum": {"argmax_agreement": 1.0, "n": 258}}, True, False),
    (_perf(0.94, 1.32, o1=False), {"o1_tidl_olcumu": True, "uyum": {"argmax_agreement": 1.0}}, False, None),
    (_perf(None, 1.32, o1=False), {"o1_tidl_olcumu": False}, False, None),
    (_perf(0.94, 1.32, vid="other"), {"o1_tidl_olcumu": True, "uyum": {"argmax_agreement": 1.0}}, False, None),
])
def test_verdict(perf, agree, valid, ok):
    k = wc.verdict(perf, agree, "cand-v1")
    assert k["gecerli"] is valid and k["gecti"] is ok
    assert ("DEĞİLDİR" in k.get("uyari", "")) is (not valid)
    assert ("sonuç yok" in wc.ozet(k)) is (not valid)


def test_informational_verdict_is_labelled():
    k = wc.verdict(_perf(0.94, 1.32), {"o1_tidl_olcumu": True, "uyum": {"argmax_agreement": 0.99, "n": 258}},
                   "cand-v1", informational=True)
    assert k["gecti"] is True and k["bilgi_amacli"] is True and "bilgi amaçlı" in wc.ozet(k).splitlines()[2]
    assert "bilgi_amacli" not in wc.verdict(_perf(0.94, 1.32), {}, "cand-v1")


def test_agree_dry_run_writes_cpu_half_only(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    m = tiny_model_dir(tmp_path / "cand", "cand-v1")
    _fake_val(tmp_path / "val.npz")
    xw, yw, _ = wm.val_windows(tmp_path / "val.npz")
    np.save(tmp_path / "w.npy", xw)
    np.save(tmp_path / "y.npy", yw)
    monkeypatch.setenv("TINY_AERO_DRY_RUN", "1")
    out = tmp_path / "u.json"
    assert wc.main(["agree", "--model-dir", str(m), "--windows", str(tmp_path / "w.npy"),
                    "--labels", str(tmp_path / "y.npy"), "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["cpu"]["durum"] == "olculdu" and r["tidl"]["durum"] == "atlandı" and r["o1_tidl_olcumu"] is False
    assert "DEĞİLDİR" in r["uyari"] and "uyum" not in r and r["pencere"] == 258


def test_agree_without_tidl_provider_is_an_explicit_status(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    m = tiny_model_dir(tmp_path / "cand", "cand-v1")
    np.save(tmp_path / "w.npy", np.zeros((4, 128, 6), np.float32))
    monkeypatch.delenv("TINY_AERO_DRY_RUN", raising=False)
    out = tmp_path / "u.json"
    wc.main(["agree", "--model-dir", str(m), "--windows", str(tmp_path / "w.npy"), "--out", str(out)])
    r = json.loads(out.read_text())
    assert r["tidl"]["durum"] in ("yok", "hata") and r["o1_tidl_olcumu"] is False and "uyum" not in r


# ------------------------------------------------------------------------------------------ session script
def _bundle(tmp_path, informational=False, second=False):
    _fake_val(tmp_path / "val.npz")
    xw, yw, _ = wm.val_windows(tmp_path / "val.npz")
    models = {"cand": tiny_model_dir(tmp_path / "src" / "cand", "cand-v1")}
    if second:  # a second bundled candidate (as in the real bundle: E09w2 + E09w4)
        models["cand2"] = tiny_model_dir(tmp_path / "src" / "cand2", "cand2-v1", seed=1)
    man = wm.build_bundle(models, xw, yw, tmp_path / "bundle", "test", "cand", informational)
    mp = tmp_path / "bundle_manifest.json"
    mp.write_text(json.dumps(man))
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    tgz = home / "wide_model_bundle.tar.gz"
    tgz.write_bytes((tmp_path / "bundle" / "wide_model_bundle.tar.gz").read_bytes())
    return tgz, mp


def _run(tmp_path, *args, timeout=300, **extra):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(home),
           "TMPDIR": str(tmp_path), "TINY_AERO_BOARD_OUT": str(tmp_path / "out"),
           "TINY_AERO_PYTHON": sys.executable, "TERM": "dumb"}
    env.update(extra)
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, env=env, timeout=timeout)


def test_session_script_help_and_plan(tmp_path):
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    _, mp = _bundle(tmp_path)
    r = _run(tmp_path, "--help")
    assert r.returncode == 0
    for flag in ("--bundle", "--budget-s", "--keep-bundle", "--plan", "--dry-run", "scp", "/boot",
                 "remote_session.sh --setup", "KART SONUCU DEĞİLDİR"):
        assert flag in r.stdout, flag
    p = _run(tmp_path, "--plan", TINY_AERO_WIDE_MANIFEST=str(mp))
    assert p.returncode == 0 and "1 aday + 1 çapa" in p.stdout and "tahmin" in p.stdout
    assert _run(tmp_path, "--budget-s", "1").returncode == 2 and _run(tmp_path, "--nope").returncode == 2


@pytest.mark.parametrize("informational", [False, True])
def test_session_script_dry_run_end_to_end_cleans_up(tmp_path, informational):
    pytest.importorskip("onnxruntime")
    tgz, mp = _bundle(tmp_path, informational, second=True)
    before = tgz.read_bytes()
    r = _run(tmp_path, "--dry-run", "--budget-s", "2", TINY_AERO_WIDE_MANIFEST=str(mp))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "KURU ÇALIŞTIRMA" in r.stdout
    out = tmp_path / "out" / "genis_model"
    perf = json.loads((out / "genis_perf.json").read_text())
    assert [v["id"] for v in perf["varyantlar"]][1:] == ["cand-v1", "cand2-v1"] and perf["o1_tidl_olcumu"] is False
    assert all(v["arka_uclar"]["cpu"]["durum"] == "olculdu" for v in perf["varyantlar"])
    k = json.loads((out / "karar.json").read_text())
    assert k["gecerli"] is False and k["gecti"] is None and k["aday"] == "cand-v1"
    assert k.get("bilgi_amacli", False) is informational and ("bilgi amaçlı" in r.stdout) is informational
    assert json.loads((out / "karar_cand.json").read_text()) == k  # karar.json = manifest "aday"
    k2 = json.loads((out / "karar_cand2.json").read_text())  # rule-D verdict for every bundled candidate
    assert k2["aday"] == "cand2-v1" and k2["gecerli"] is False and k2["gecti"] is None
    assert k2.get("bilgi_amacli", False) is informational and (out / "OZET_cand2.md").is_file()
    for name in ("uyum_cand.json", "uyum_cand2.json", "uyum_model_juri.json"):
        u = json.loads((out / name).read_text())
        assert u["tidl"]["durum"] == "atlandı" and u["cpu"]["durum"] == "olculdu"
    oturum = json.loads((out / "oturum.json").read_text())
    assert oturum["kuru_calistirma"] is True and "DEĞİLDİR" in oturum["uyari"]
    assert oturum["sure_s"]["toplam"] < 45 * 60
    assert "sonuç yok" in (out / "OZET.md").read_text()
    # a dry run never deletes the bundle (it may be the only copy); the unpacked copy is always removed
    assert tgz.read_bytes() == before and "paket duruyor" in r.stdout and not list(tmp_path.glob("tiny-aero-genis.*"))
    for f in out.rglob("*"):
        if f.is_file() and f.suffix in (".json", ".txt", ".md"):
            t = f.read_text()
            assert str(tmp_path) not in t and str(ROOT) not in t, f


def test_session_script_refuses_a_modified_bundle(tmp_path):
    tgz, mp = _bundle(tmp_path)
    raw = gzip.decompress(tgz.read_bytes())
    tgz.write_bytes(gzip.compress(raw + b"\0" * 512))
    r = _run(tmp_path, "--dry-run", TINY_AERO_WIDE_MANIFEST=str(mp))
    assert r.returncode == 3 and "SHA256" in r.stdout
    out = tmp_path / "out" / "genis_model"
    assert not (out / "genis_perf.json").exists() and tgz.exists()


def test_session_script_needs_root_and_edge_env_without_dry_run(tmp_path):
    import os

    if os.geteuid() == 0:
        pytest.skip("running as root")
    _, mp = _bundle(tmp_path)
    r = _run(tmp_path, TINY_AERO_WIDE_MANIFEST=str(mp))
    assert r.returncode == 1 and "root" in r.stdout


# ------------------------------------------------------------------------------------------ committed result
def test_committed_result_is_negative_and_no_optional_model_folder_was_added():
    k = json.loads((wm.BENCH / "karar_a_c.json").read_text())
    assert k["secilen"] is None and not (ROOT / "model_genis").exists()
    assert all(r["C"]["gecti"] is False for r in k["adaylar"].values())
    man = json.loads((wm.BENCH / "bundle_manifest.json").read_text())
    assert man["bilgi_amacli"] is True and man["aday"] == "E09w2" and man["pencere_sayisi"] == 258
    assert not any("test" in rel for rel in man["dosyalar"])


def test_committed_dry_run_is_raw_script_output_and_not_a_board_result():
    d = wm.BENCH / "kuru_calistirma_arm64"
    assert not (wm.BENCH / "kuru_calistirma_arm64.json").exists()  # the hand-made digest was replaced
    man = json.loads((wm.BENCH / "bundle_manifest.json").read_text())
    pk = json.loads((d / "paket_denetimi.json").read_text())
    assert pk["paket_tutuyor"] is True and pk["paket_sha256"] == man["paket_sha256"]
    assert json.loads((d / "oturum.json").read_text())["kuru_calistirma"] is True
    perf = json.loads((d / "genis_perf.json").read_text())
    assert perf["o1_tidl_olcumu"] is False and perf["ortam"]["kuru_calistirma"] is True
    assert all(v["arka_uclar"]["tidl"]["durum"] == "atlandı" for v in perf["varyantlar"])
    for key in man["modeller"]:
        k = json.loads((d / f"karar_{key}.json").read_text())
        assert k["gecerli"] is False and k["gecti"] is None and k["bilgi_amacli"] is True
    assert json.loads((d / "karar.json").read_text()) == json.loads((d / f"karar_{man['aday']}.json").read_text())
    for f in d.iterdir():
        t = f.read_text()
        assert "/home/" not in t and "/Users/" not in t and "/team" not in t and "/tmp" not in t, f
