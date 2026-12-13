"""ADR-0022: classical RandomForest baseline on the ADR-0020 LOMO folds, and CNN LOMO seeds 2-3 evaluation.

python -m training.lomo_classical rf [--seeds 1,2,3]       # -> benchmarks/dogrulama_2026-12-14/lomo_klasik_rf.json
python -m training.lomo_classical cnn [--seeds 2,3]        # -> benchmarks/dogrulama_2026-12-14/lomo_cnn_tohum_1_3.json

The RandomForest is the E01 best classical model (training/baselines.make_rf, 84 hand-crafted features from the
6 axes), refitted per fold and seed; train impacts are built exactly as training/train.py does. Metrics share the
definitions of training/cv_lomo.py (rigour_common). Test flights are never loaded (asserted).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.rigour_common import (BOOT_N, BOOT_SEED, FOLDS, LOMO_DATA, LOMO_RUNS, _clean,  # noqa: E402
                                    assert_no_test, block_bootstrap, block_ids, confusion,
                                    git_commit, macro_f1, macro_f1_cm, prop, real_f1_2class, real_f1_2class_cm)

OUT_DIR = ROOT / "benchmarks" / "dogrulama_2026-12-14"
LOMO_CV = ROOT / "benchmarks" / "dogrulama_2026-12-12" / "lomo_cv.json"
E01_H2 = ROOT / "benchmarks" / "dogrulama_2026-12-09" / "hipotezler_h2_h5.json"
IMPACT = 2
MARGIN = 0.05  # ADR-0022 comparison rule


# --------------------------------------------------------------------------- pure helpers (tested)


def compare_rule(rf_median: float, cnn_median: float, margin: float = MARGIN) -> str:
    """ADR-0022 primary comparison on the 2-class-view LOMO median."""
    if rf_median >= cnn_median + margin - 1e-12:
        return "rf_better"
    if cnn_median >= rf_median + margin - 1e-12:
        return "cnn_better"
    return "no_difference"


def summarize(vals: Sequence[float]) -> Dict[str, object]:
    v = np.asarray(vals, float)
    return {"median": round(float(np.median(v)), 4), "min": round(float(v.min()), 4), "max": round(float(v.max()), 4),
            "mean": round(float(v.mean()), 4), "n": int(len(v))}


def paired_block_bootstrap(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, strata: np.ndarray, blocks: np.ndarray,
                           metric: Callable[[np.ndarray], float] = real_f1_2class_cm, n_cls: int = 3,
                           n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> Dict[str, object]:
    """Difference metric(a) - metric(b) with the same resampled blocks for both models (stratified by flight)."""
    rng = np.random.default_rng(seed)
    y, pa, pb = np.asarray(y), np.asarray(pa), np.asarray(pb)
    cma, cmb = [], []
    for s in sorted(set(np.asarray(strata).tolist())):
        bl = np.unique(blocks[strata == s])
        ix = [np.where(blocks == b)[0] for b in bl]
        cma.append(np.stack([confusion(y[i], pa[i], n_cls) for i in ix]))
        cmb.append(np.stack([confusion(y[i], pb[i], n_cls) for i in ix]))
    diffs = np.empty(n_boot)
    for r in range(n_boot):
        ca = np.zeros((n_cls, n_cls))
        cb = np.zeros((n_cls, n_cls))
        for a, b in zip(cma, cmb):
            pick = rng.integers(0, len(a), size=len(a))
            ca += a[pick].sum(0)
            cb += b[pick].sum(0)
        diffs[r] = metric(ca) - metric(cb)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    point = metric(confusion(y, pa, n_cls)) - metric(confusion(y, pb, n_cls))
    return {"point": round(float(point), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "share_boot_above_0": round(float((diffs > 0).mean()), 4), "n_boot": n_boot,
            "n_blocks": int(sum(len(a) for a in cma))}


def heldout_metrics(y: np.ndarray, pred: np.ndarray, g: np.ndarray) -> Dict[str, object]:
    """Same entries as training/cv_lomo.py (last checkpoint) for one fold."""
    real = y != IMPACT
    per_flight = {}
    for f in sorted(set(g[real].tolist())):
        m = real & (g == f)
        per_flight[f] = prop(int((pred[m] == y[m]).sum()), int(m.sum()))
    return {"real_macro_f1": round(macro_f1(y[real], pred[real]), 4),
            "real_macro_f1_2class": round(real_f1_2class(y[real], pred[real]), 4),
            "macro_f1_3class": round(macro_f1(y, pred), 4),
            "impact_recall": round(float((pred[~real] == IMPACT).mean()), 4),
            "real_windows_called_impact": int((pred[real] == IMPACT).sum()),
            "confusion_3class": confusion(y, pred).tolist(), "per_flight_accuracy": per_flight}


def write_json(name: str, obj) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / name
    p.write_text(json.dumps(_clean(obj), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


# --------------------------------------------------------------------------- data


def load_fold(fold: str, expected: Optional[Dict] = None):
    from training.prepare_data import array_hash

    d = np.load(LOMO_DATA / fold / "train.npz", allow_pickle=False)
    xtr, ytr, gtr = d["x"].astype(np.float32), d["y"].astype(np.int64), d["g"]
    v = np.load(LOMO_DATA / fold / "val.npz", allow_pickle=False)
    xva, yva, gva = v["x"].astype(np.float32), v["y"].astype(np.int64), v["g"]
    meta = json.loads((LOMO_DATA / fold / "val_meta.json").read_text())
    man = json.loads((LOMO_DATA / fold / "dataset_manifest.json").read_text())
    assert_no_test(gtr)
    assert_no_test(gva)
    assert not set(gtr.tolist()) & set(gva.tolist()), "train/held-out flight leakage"
    sha = {"train": {"n": int(len(ytr)), "sha256": array_hash(xtr, ytr)},
           "val": {"n": int(len(yva)), "sha256": array_hash(xva, yva)}}
    if expected is not None and sha != expected:
        raise RuntimeError(f"{fold}: fold data differ from the ADR-0020 manifest ({sha} != {expected})")
    t0 = np.array([m["t0"] for m in meta])
    blk = block_ids([f"{fold}:{f}" for f in gva], t0)
    return {"xtr": xtr, "ytr": ytr, "gtr": gtr, "xva": xva, "yva": yva, "gva": gva, "blk": blk, "sha": sha,
            "fs": float(man["config"]["sample_rate_hz"]), "classes": man["classes"]}


# --------------------------------------------------------------------------- RF


def _features(x: np.ndarray, fs: float, channels: Sequence[str]) -> np.ndarray:
    from training.baselines import extract_features, feature_columns

    F, names = extract_features(x, fs)
    return F[:, feature_columns(names, channels)]


def fit_predict_rf(D: Dict, seed: int, rf_seed: int, channels: Sequence[str], cache: Dict) -> np.ndarray:
    from training.baselines import build_train_with_impacts, make_rf

    key = ("val", tuple(channels))
    if key not in cache:
        cache[key] = _features(D["xva"], D["fs"], channels)
    xtr, ytr, _ = build_train_with_impacts(D["xtr"], D["ytr"], D["gtr"], D["fs"], IMPACT, seed=seed)
    n_real = len(D["ytr"])
    rkey = ("train_real", tuple(channels))
    if rkey not in cache:
        cache[rkey] = _features(xtr[:n_real], D["fs"], channels)
    Ftr = np.concatenate([cache[rkey], _features(xtr[n_real:], D["fs"], channels)])
    return make_rf(rf_seed).fit(Ftr, ytr).predict(cache[key]).astype(np.int64)


def cmd_rf(a) -> None:
    import sklearn

    from training.baselines import CHANNELS

    t_all = time.time()
    lomo = json.loads(LOMO_CV.read_text())
    six, eight = list(CHANNELS[:6]), list(CHANNELS)
    res: Dict[str, object] = {
        "protocol": "docs/adr/0022-lomo-classical-baseline.md (A)", "git_commit": git_commit(),
        "model": "RandomForest(300 trees, min_samples_leaf=2, class_weight=balanced) = training/baselines.make_rf",
        "features": "training/baselines.extract_features, 6 axes x 14 statistics = 84 features",
        "train_impacts": "training/baselines.build_train_with_impacts (identical to training/train.py; pool seed s+1000)",
        "seed_policy": "seed s -> impact pool seed s and RandomForest random_state s; primary seed 1",
        "folds": FOLDS, "seeds": a.seeds, "test_flights_used": False,
        "env": {"python": sys.version.split()[0], "numpy": np.__version__, "sklearn": sklearn.__version__},
        "runs": {}}
    oof = {s: {"y": [], "p": [], "g": [], "blk": []} for s in a.seeds}
    cnn_oof = {"p": []}
    for fold in FOLDS:
        D = load_fold(fold, lomo["runs"][f"{fold}_s1"]["dataset_sha256"])
        y, g, blk = D["yva"], D["gva"], D["blk"]
        real = y != IMPACT
        cache: Dict = {}
        for seed in a.seeds:
            t0 = time.time()
            pred = fit_predict_rf(D, seed, seed, six, cache)
            e = heldout_metrics(y, pred, g)
            e["fit_predict_seconds"] = round(time.time() - t0, 1)
            if seed == 1:
                e["real_macro_f1_block_bootstrap"] = block_bootstrap(y[real], pred[real], g[real], blk[real])
                e["real_macro_f1_2class_block_bootstrap"] = block_bootstrap(y[real], pred[real], g[real], blk[real],
                                                                            metric=real_f1_2class_cm)
            res["runs"][f"{fold}_s{seed}"] = {"dataset_sha256": D["sha"], **e}
            o = oof[seed]
            o["y"].append(y[real])
            o["p"].append(pred[real])
            o["g"].append(np.array([f"{fold}:{f}" for f in g[real]]))
            o["blk"].append(np.array([f"{fold}:{b}" for b in blk[real]]))
            if seed == 1:
                cnn = np.load(LOMO_RUNS / f"{fold}_s1" / "heldout_proba_last.npz", allow_pickle=False)
                if not (np.array_equal(cnn["y"], y) and np.array_equal(cnn["g"], g)):
                    raise RuntimeError(f"{fold}: CNN held-out rows do not match val.npz")
                cp = cnn["p"].argmax(1)
                c_ref = lomo["runs"][f"{fold}_s1"]["last"]
                if round(real_f1_2class(y[real], cp[real]), 4) != c_ref["real_macro_f1_2class"]:
                    raise RuntimeError(f"{fold}: CNN held-out predictions do not reproduce lomo_cv.json")
                cnn_oof["p"].append(cp[real])
            print(f"{fold} s{seed}: RF real F1 {e['real_macro_f1']} 2class {e['real_macro_f1_2class']} "
                  f"3class {e['macro_f1_3class']} ({e['fit_predict_seconds']}s)", flush=True)
        # secondary (information only): 112 features incl. magnitudes, seed 1
        p112 = fit_predict_rf(D, 1, 1, eight, cache)
        res["runs"][f"{fold}_s1"]["secondary_112_features"] = {
            k: v for k, v in heldout_metrics(y, p112, g).items() if k in
            ("real_macro_f1", "real_macro_f1_2class", "macro_f1_3class")}
        if fold == "M3":  # E01 reproduction check (random_state 0, impact seed 1)
            p0 = fit_predict_rf(D, 1, 0, six, cache)
            h2 = json.loads(E01_H2.read_text())["H2"]["val"]["all6_axes"]["3class"]["macro_f1"]
            res["reproduction_check_M3_vs_E01"] = {
                "note": "fold M3 == original split; RF random_state 0 + impact seed 1 must equal E01 (H2 all6_axes)",
                "lomo_M3_3class": round(macro_f1(y, p0), 4), "e01_val_3class": round(float(h2), 4)}

    per_seed = {}
    for seed in a.seeds:
        r = [res["runs"][f"{f}_s{seed}"] for f in FOLDS]
        per_seed[str(seed)] = {k: summarize([x[k] for x in r])
                               for k in ("real_macro_f1", "real_macro_f1_2class", "macro_f1_3class")}
    res["distribution_per_seed"] = per_seed
    res["per_fold_seed_mean_2class"] = {f: round(float(np.mean([res["runs"][f"{f}_s{s}"]["real_macro_f1_2class"]
                                                                for s in a.seeds])), 4) for f in FOLDS}
    res["secondary_112_features_seed1"] = {
        k: summarize([res["runs"][f"{f}_s1"]["secondary_112_features"][k] for f in FOLDS])
        for k in ("real_macro_f1", "real_macro_f1_2class", "macro_f1_3class")}

    # pooled OOF (seed 1) and paired comparison with the committed CNN seed 1
    o = oof[1]
    yy, pp, gg = (np.concatenate(o[k]) for k in ("y", "p", "g"))
    _, bb = np.unique(np.concatenate(o["blk"]), return_inverse=True)
    cp = np.concatenate(cnn_oof["p"])
    res["pooled_oof_seed1"] = {"official": block_bootstrap(yy, pp, gg, bb),
                               "2class": block_bootstrap(yy, pp, gg, bb, metric=real_f1_2class_cm)}
    cnn_d = lomo["distribution_real_macro_f1_2class_last"]
    rf_d = per_seed["1"]["real_macro_f1_2class"]
    per_fold = {}
    for f in FOLDS:
        c, r = lomo["runs"][f"{f}_s1"]["last"], res["runs"][f"{f}_s1"]
        per_fold[f] = {"cnn_2class": c["real_macro_f1_2class"], "rf_2class": r["real_macro_f1_2class"],
                       "cnn_official": c["real_macro_f1"], "rf_official": r["real_macro_f1"],
                       "cnn_3class": c["macro_f1_3class"], "rf_3class": r["macro_f1_3class"],
                       "winner_2class": ("cnn" if c["real_macro_f1_2class"] > r["real_macro_f1_2class"] else
                                         "rf" if r["real_macro_f1_2class"] > c["real_macro_f1_2class"] else "tie")}
    res["comparison_cnn_vs_rf_seed1"] = {
        "rule": "ADR-0022: 2-class-view LOMO median; RF >= CNN + 0.05 -> rf_better; CNN >= RF + 0.05 -> cnn_better; "
                "else no_difference",
        "cnn_source": "benchmarks/dogrulama_2026-12-12/lomo_cv.json (seed 1, last epoch)",
        "cnn_median_2class": cnn_d["median"], "rf_median_2class": rf_d["median"],
        "median_difference_rf_minus_cnn": round(rf_d["median"] - cnn_d["median"], 4),
        "result": compare_rule(rf_d["median"], cnn_d["median"]),
        "cnn_median_official": lomo["distribution_real_macro_f1_last"]["median"],
        "rf_median_official": per_seed["1"]["real_macro_f1"]["median"],
        "cnn_median_3class": lomo["distribution_macro_f1_3class_last"]["median"],
        "rf_median_3class": per_seed["1"]["macro_f1_3class"]["median"],
        "per_fold": per_fold,
        "folds_won_2class": {w: sum(v["winner_2class"] == w for v in per_fold.values()) for w in ("cnn", "rf", "tie")},
        "pooled_oof_2class_paired_difference_cnn_minus_rf": paired_block_bootstrap(yy, cp, pp, gg, bb),
        "pooled_oof_official_paired_difference_cnn_minus_rf": paired_block_bootstrap(yy, cp, pp, gg, bb,
                                                                                     metric=macro_f1_cm)}
    res["notes"] = ["NO_FAULT1 is held out in two folds (M1 and M6); the pooled OOF set contains it twice.",
                    "Held-out impacts are semi-synthetic (inject_impact, seed 101); real-data F1 excludes them.",
                    "Features are computed on the raw SI windows exactly as in E01 (no accelerometer DC removal)."]
    res["total_seconds"] = round(time.time() - t_all, 1)
    p = write_json("lomo_klasik_rf.json", res)
    print("wrote", p, "|", res["comparison_cnn_vs_rf_seed1"]["result"], rf_d, cnn_d)


# --------------------------------------------------------------------------- CNN seeds


def cmd_cnn(a) -> None:
    import torch

    from training.cv_lomo import load_model, predict_proba

    torch.set_num_threads(a.threads)
    lomo = json.loads(LOMO_CV.read_text())
    runs_dir = Path(a.runs_dir).expanduser()
    res: Dict[str, object] = {
        "protocol": "docs/adr/0022-lomo-classical-baseline.md (B); completes ADR-0020 (a) seeds 2 and 3",
        "git_commit": git_commit(), "recipe": lomo["recipe"], "folds": FOLDS,
        "seeds_new": a.seeds, "seed1_source": "benchmarks/dogrulama_2026-12-12/lomo_cv.json (not retrained)",
        "test_flights_used": False, "runs": {}}
    for fold in FOLDS:
        D = load_fold(fold, lomo["runs"][f"{fold}_s1"]["dataset_sha256"])
        y, g = D["yva"], D["gva"]
        for seed in a.seeds:
            rdir = runs_dir / f"{fold}_s{seed}"
            run = json.loads((rdir / "run.json").read_text())
            model, ck = load_model(rdir / "last.pt")
            pred = predict_proba(model, ck, D["xva"]).argmax(1)
            e = heldout_metrics(y, pred, g)
            e.update({"epoch": int(ck["epoch"]), "epochs_run": len(run["history"]),
                      "train_seconds": round(run["train_seconds"], 1), "dataset_sha256": D["sha"]})
            res["runs"][f"{fold}_s{seed}"] = e
            print(f"{fold} s{seed}: real F1 {e['real_macro_f1']} 2class {e['real_macro_f1_2class']}", flush=True)
    seeds = [1] + list(a.seeds)
    keys = ("real_macro_f1", "real_macro_f1_2class", "macro_f1_3class")

    def val(fold: str, seed: int, k: str) -> float:
        return lomo["runs"][f"{fold}_s1"]["last"][k] if seed == 1 else res["runs"][f"{fold}_s{seed}"][k]

    res["per_fold"] = {f: {k: {"per_seed": {str(s): val(f, s, k) for s in seeds},
                               "mean": round(float(np.mean([val(f, s, k) for s in seeds])), 4),
                               "range": round(float(np.ptp([val(f, s, k) for s in seeds])), 4)} for k in keys}
                       for f in FOLDS}
    res["distribution_per_seed"] = {str(s): {k: summarize([val(f, s, k) for f in FOLDS]) for k in keys} for s in seeds}
    res["distribution_of_seed_means"] = {k: summarize([res["per_fold"][f][k]["mean"] for f in FOLDS]) for k in keys}
    rf_path = OUT_DIR / "lomo_klasik_rf.json"
    if rf_path.is_file():
        rf = json.loads(rf_path.read_text())
        if sorted(rf["seeds"]) == sorted(seeds):
            rf_mean = rf["per_fold_seed_mean_2class"]
            cnn_mean = {f: res["per_fold"][f]["real_macro_f1_2class"]["mean"] for f in FOLDS}
            cm, rm = float(np.median(list(cnn_mean.values()))), float(np.median(list(rf_mean.values())))
            res["secondary_comparison_seed_means_2class"] = {
                "note": "ADR-0022 secondary; does not change the primary (seed 1) result",
                "cnn_median_of_seed_means": round(cm, 4), "rf_median_of_seed_means": round(rm, 4),
                "difference_rf_minus_cnn": round(rm - cm, 4), "rule_applied_for_information": compare_rule(rm, cm),
                "per_fold": {f: {"cnn": cnn_mean[f], "rf": rf_mean[f]} for f in FOLDS}}
    p = write_json("lomo_cnn_tohum_1_3.json", res)
    print("wrote", p, res["distribution_of_seed_means"])


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("rf", "cnn"))
    ap.add_argument("--seeds", type=lambda s: [int(v) for v in s.split(",")], default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--runs-dir", default=str(LOMO_RUNS))
    a = ap.parse_args(argv)
    if a.seeds is None:
        a.seeds = [1, 2, 3] if a.command == "rf" else [2, 3]
    if a.command == "rf" and 1 not in a.seeds:
        ap.error("seed 1 is the pre-registered primary seed")
    {"rf": cmd_rf, "cnn": cmd_cnn}[a.command](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
