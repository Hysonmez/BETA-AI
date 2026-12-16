"""Severity-head confound controls (ADR-0020 (e); SCI-06). Never loads the test flights.

python -m training.severity_controls controls   # e1 negative control, e2 val per-flight, e3 ESC covariates
python -m training.severity_controls lomo       # e4 LOMO severity distribution (needs training.cv_lomo models)
-> benchmarks/dogrulama_2026-12-12/siddet_kontrolleri.json (both parts merged into one file)
python -m training.severity_controls lomo3      # ADR-0033: e4 over seeds 1-3 (seed-1 parity first)
-> benchmarks/dogrulama_2026-12-16/siddet_lomo_3tohum/siddet_lomo_3tohum.json

Checkpoints are resolved with rigour_common.lomo_run_dir (seed 1: lomo_runs, seeds 2-3: lomo_runs_adr0022). A missing
checkpoint is an error raised before any computation (ADR-0033; it used to be skipped silently).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from training.rigour_common import (DATA_375, FOLDS, LOMO_DATA, OUT_DIR, JuryOnnx,  # noqa: E402
                                    adr_commit, assert_no_test, fold_heldout, git_commit, lomo_run_dir, macro_f1, prop,
                                    sha256_file, write_json)

SEV = ["yok", "hafif", "agir"]
OUT_NAME = "siddet_kontrolleri.json"
NEG_FLIGHTS = ("NO_FAULT1", "NO_FAULT2", "NO_FAULT3")


def sev_label(f: str) -> int:
    return 0 if f.startswith("NO_FAULT") else (1 if f.endswith("_5") else 2)


def load_real(split: str):
    d = np.load(DATA_375 / f"{split}.npz", allow_pickle=False)
    meta = json.loads((DATA_375 / f"{split}_meta.json").read_text())
    real = np.where(d["y"] != 2)[0]
    assert_no_test(d["g"])
    return d["x"][real], d["g"][real], np.array([meta[i]["t0"] for i in real])


def train_mlp(xtr, ytr, seed, n_out=3, epochs=30, bs=256, lr=1e-3, wd=1e-2):
    """Same head architecture / optimiser as training/severity.py (mlp32), last epoch, on fixed embeddings."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = nn.Sequential(nn.Linear(xtr.shape[1], 32), nn.ReLU(), nn.Linear(32, n_out))
    counts = np.bincount(ytr, minlength=n_out).astype(np.float64)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (n_out * np.maximum(counts, 1)), dtype=torch.float32))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    xt = torch.from_numpy(xtr.astype(np.float32))
    yt = torch.from_numpy(ytr.astype(np.int64))
    for _ in range(epochs):
        perm = rng.permutation(len(xt))
        for i in range(0, len(perm), bs):
            idx = torch.from_numpy(perm[i:i + bs])
            loss = lossf(head(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    head.eval()
    return head


def predict_mlp(head, x):
    import torch

    with torch.no_grad():
        return head(torch.from_numpy(x.astype(np.float32))).numpy().argmax(1)


def balanced_acc(y, p, n=3):
    return float(np.mean([np.mean(p[y == k] == k) for k in range(n) if (y == k).any()]))


def esc_covariates(flight: str, t_mid: np.ndarray) -> np.ndarray:
    """Per window: mean RPM over 6 motors, total current, mean voltage, RPM spread across motors."""
    import scipy.io as sio

    raw = Path("~/code/tiny-aero-data/raw/uavfd").expanduser()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sio.loadmat(raw / f"{flight}.mat", squeeze_me=True,
                        variable_names=["ESC_label"] + [f"ESC_{k}" for k in range(6)])
    lab = list(m["ESC_label"])
    rpm, cur, volt = [], [], []
    for k in range(6):
        e = m[f"ESC_{k}"]
        t = e[:, lab.index("TimeUS")] * 1e-6
        rpm.append(np.interp(t_mid, t, e[:, lab.index("RPM")]))
        cur.append(np.interp(t_mid, t, e[:, lab.index("Curr")]))
        volt.append(np.interp(t_mid, t, e[:, lab.index("Volt")]))
    rpm, cur, volt = np.stack(rpm), np.stack(cur), np.stack(volt)
    return np.stack([rpm.mean(0), cur.sum(0), volt.mean(0), rpm.std(0)], axis=1)


def ols(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    r2 = 1 - (r @ r) / ((y - y.mean()) @ (y - y.mean()))
    return beta, float(r2)


def cmd_controls(_a) -> dict:
    model = JuryOnnx()
    xtr, gtr, ttr = load_real("train")
    xva, gva, tva = load_real("val")
    out = {"model": {"onnx_sha256": model.onnx_sha256, "model_version": model.manifest.model_version}}
    # ---- e1 negative control: flight identity among three healthy flights, time split inside each flight
    sel = np.isin(gtr, NEG_FLIGHTS)
    x1, g1, t1 = xtr[sel], gtr[sel], ttr[sel]
    emb = model.run(x1)["embedding"]
    y1 = np.array([NEG_FLIGHTS.index(f) for f in g1])
    tr = np.zeros(len(y1), bool)
    te = np.zeros(len(y1), bool)
    for k, f in enumerate(NEG_FLIGHTS):
        m = g1 == f
        ts = np.quantile(t1[m], 0.7)
        tr |= m & (t1 < ts - 1.0)
        te |= m & (t1 > ts + 1.0)
    per_seed = {}
    for s in (1, 2, 3):
        head = train_mlp(emb[tr], y1[tr], s)
        p = predict_mlp(head, emb[te])
        per_seed[str(s)] = {"balanced_accuracy": round(balanced_acc(y1[te], p), 4),
                            "per_flight_recall": {f: prop(int((p[y1[te] == k] == k).sum()), int((y1[te] == k).sum()))
                                                  for k, f in enumerate(NEG_FLIGHTS)}}
    ba = float(np.mean([v["balanced_accuracy"] for v in per_seed.values()]))
    out["e1_negative_control_flight_identity"] = {
        "flights": list(NEG_FLIGHTS), "split": "per flight: first 70% train / last 30% eval, 1 s gap",
        "n_train": int(tr.sum()), "n_eval": int(te.sum()), "chance": round(1 / 3, 4), "per_seed": per_seed,
        "balanced_accuracy_mean": round(ba, 4),
        "verdict": ("strong_flight_identity (severity claim cannot exclude the confound; stays conservative)"
                    if ba >= 0.80 else "weak_flight_identity" if ba <= 0.50 else "inconclusive"),
        "rule": ">= 0.80 strong; <= 0.50 weak; otherwise inconclusive (ADR-0020)"}
    print("e1", out["e1_negative_control_flight_identity"]["balanced_accuracy_mean"], flush=True)
    # ---- e2 validation flights: jury severity head per flight and per thirds of the flight
    sv = model.run(xva)["severity_logits"].argmax(1)
    yv = np.array([sev_label(f) for f in gva])
    e2 = {}
    for f in sorted(set(gva.tolist())):
        m = gva == f
        tt = tva[m]
        edges = np.quantile(tt, [1 / 3, 2 / 3])
        part = np.digitize(tt, edges)
        e2[f] = {"label": SEV[sev_label(f)], **prop(int((sv[m] == yv[m]).sum()), int(m.sum())),
                 "pred_counts": {c: int((sv[m] == i).sum()) for i, c in enumerate(SEV)},
                 "accuracy_by_third": [prop(int((sv[m][part == j] == yv[m][part == j]).sum()), int((part == j).sum()))
                                       for j in range(3)]}
    out["e2_validation_per_flight"] = {"macro_f1": round(macro_f1(yv, sv), 4), "flights": e2,
                                       "note": "validation was used to choose the severity head (ADR-0008); not unbiased"}
    print("e2", out["e2_validation_per_flight"]["macro_f1"], flush=True)
    # ---- e3 ESC covariates on the 10 non-test faulty flights
    xs, gs, ts = (np.concatenate([a, b]) for a, b in ((xtr, xva), (gtr, gva), (ttr, tva)))
    fm = np.array([f.startswith("FAULT") for f in gs])
    xs, gs, ts = xs[fm], gs[fm], ts[fm]
    sl = model.run(xs)["severity_logits"]
    d = sl[:, 2] - sl[:, 1]
    cov = np.concatenate([esc_covariates(f, ts[gs == f] + 64 / 375.0) for f in sorted(set(gs.tolist()))])
    order = np.concatenate([np.where(gs == f)[0] for f in sorted(set(gs.tolist()))])
    d, gs_o = d[order], gs[order]
    heavy = np.array([f.endswith("_10") for f in gs_o], float)
    motors = sorted({f.split("_")[1] for f in gs_o})
    fe = np.stack([np.array([f.split("_")[1] == mo for f in gs_o], float) for mo in motors], 1)
    covz = (cov - cov.mean(0)) / np.maximum(cov.std(0), 1e-9)
    b0, r20 = ols(d, np.column_stack([heavy, fe]))
    b1, r21 = ols(d, np.column_stack([heavy, covz, fe]))
    names = ["rpm_mean", "current_total", "voltage_mean", "rpm_spread"]
    per_flight_cov = {f: {n: round(float(cov[gs_o == f][:, i].mean()), 2) for i, n in enumerate(names)}
                      for f in sorted(set(gs_o.tolist()))}
    out["e3_esc_covariates"] = {
        "flights": sorted(set(gs_o.tolist())), "n_windows": int(len(d)),
        "response": "severity_logit[agir] - severity_logit[hafif] (jury head)",
        "heavy_coef_without_covariates": round(float(b0[0]), 3), "r2_without": round(r20, 4),
        "heavy_coef_with_covariates": round(float(b1[0]), 3), "r2_with": round(r21, 4),
        "covariate_coefs_per_sd": {n: round(float(b1[1 + i]), 3) for i, n in enumerate(names)},
        "heavy_coef_retained_fraction": round(float(b1[0] / b0[0]), 3) if b0[0] else None,
        "corr_heavy_vs_covariate": {n: round(float(np.corrcoef(heavy, cov[:, i])[0, 1]), 3) for i, n in enumerate(names)},
        "per_flight_mean_covariates": per_flight_cov,
        "caveats": ["window-level OLS; windows are dependent and there is one 5% and one 10% flight per motor, so "
                    "standard errors are not reported", "train flights are the head's training data (in-sample)",
                    "motor fixed effects included in both models"]}
    print("e3", out["e3_esc_covariates"]["heavy_coef_without_covariates"],
          out["e3_esc_covariates"]["heavy_coef_with_covariates"], flush=True)
    return out


def checkpoint_paths(folds, seeds) -> dict:
    """(fold, seed) -> last.pt path via lomo_run_dir; raises FileNotFoundError listing every missing checkpoint."""
    paths = {(f, int(s)): lomo_run_dir(f, int(s)) / "last.pt" for s in seeds for f in folds}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"LOMO checkpoints missing for {len(missing)} fold x seed run(s) "
                                f"(no run is skipped silently, ADR-0033): {missing}")
    return paths


def e4_rows(seeds, threads: int) -> dict:
    """ADR-0020 (e) 4 rows '<fold>_s<seed>' for the given seeds (definition unchanged)."""
    import torch

    from training.cv_lomo import load_model
    from tiny_aero.preprocessing import batch_to_input

    torch.set_num_threads(threads)
    paths = checkpoint_paths(FOLDS, seeds)  # fail loudly before any work
    rows = {}
    for fold in FOLDS:
        tr = np.load(LOMO_DATA / fold / "train.npz", allow_pickle=False)
        va = np.load(LOMO_DATA / fold / "val.npz", allow_pickle=False)
        assert_no_test(tr["g"])
        assert_no_test(va["g"])
        rv = va["y"] != 2
        xtr, gtr = tr["x"], tr["g"]
        xva, gva = va["x"][rv], va["g"][rv]
        ytr = np.array([sev_label(f) for f in gtr])
        yva = np.array([sev_label(f) for f in gva])
        for seed in seeds:
            ck_path = paths[(fold, int(seed))]
            base, ck = load_model(ck_path)
            mean, std = np.asarray(ck["norm_mean"], np.float32), np.asarray(ck["norm_std"], np.float32)

            def embed(x):
                outs = []
                with torch.no_grad():
                    for i in range(0, len(x), 2048):
                        xin = torch.from_numpy(batch_to_input(x[i:i + 2048], mean, std, bool(ck["accel_dc_removal"])))
                        outs.append(torch.flatten(base.gap(base.features(xin)), 1).numpy())
                return np.concatenate(outs)

            head = train_mlp(embed(xtr), ytr, seed)
            p = predict_mlp(head, embed(xva))
            f1 = macro_f1(yva, p)
            rows[f"{fold}_s{seed}"] = {"heldout": fold_heldout(fold), "severity_macro_f1": round(f1, 4),
                                       "per_flight": {f: prop(int((p[gva == f] == yva[gva == f]).sum()),
                                                              int((gva == f).sum())) for f in sorted(set(gva.tolist()))},
                                       "checkpoint": f"{ck_path.parent.parent.name}/{ck_path.parent.name}/last.pt",
                                       "checkpoint_sha256": sha256_file(ck_path)}
            print(fold, seed, round(f1, 4), flush=True)
    return rows


def cmd_lomo(a) -> dict:
    rows = e4_rows(a.seeds, a.threads)
    v = np.array([r["severity_macro_f1"] for r in rows.values()])
    return {"e4_lomo_severity": {
        "head": "mlp32 on the fold's last-epoch trunk, 30 epochs, last epoch, no augmentation (fixed embeddings)",
        "deviation": "training/severity.py trains through the trunk with yaw/flip augmentation and picks the epoch "
                     "on validation; here the embeddings are fixed and the last epoch is used (no held-out "
                     "selection)",
        "runs": rows, "median": round(float(np.median(v)), 4) if len(v) else None,
        "min": round(float(v.min()), 4) if len(v) else None, "max": round(float(v.max()), 4) if len(v) else None,
        "test_reference_macro_f1": 0.802}}


# ---------------------------------------------------------------- ADR-0033 (three seeds)
ADR33 = "docs/adr/0033-siddet-lomo-3-tohum.md"
OUT3_DIR = ROOT / "benchmarks" / "dogrulama_2026-12-16" / "siddet_lomo_3tohum"
OUT3_NAME = "siddet_lomo_3tohum.json"
REF_E4 = OUT_DIR / OUT_NAME  # committed seed-1 reference (never rewritten by lomo3)
TEST_REF = 0.802
PARITY_F1_TOL = 0.002
PARITY_K_FRAC = 0.005
K1_MAX, K2_MIN, RANGE_NOTE, CHANCE_NEAR = 0.65, 0.75, 0.15, 0.40


def parity_check(new_runs: dict, ref_runs: dict, folds=tuple(FOLDS)) -> dict:
    """ADR-0033 seed-1 parity: BIREBIR / TOLERANS_ICINDE / TUTMADI against the committed e4 runs."""
    detail, exact, within = {}, True, True
    for fold in folds:
        key = f"{fold}_s1"
        if key not in new_runs or key not in ref_runs:
            detail[key] = {"missing": True}
            exact = within = False
            continue
        a, b = new_runs[key], ref_runs[key]
        d_f1 = round(float(a["severity_macro_f1"]) - float(b["severity_macro_f1"]), 4)
        flights = {}
        for f in sorted(set(a["per_flight"]) | set(b["per_flight"])):
            pa, pb = a["per_flight"].get(f), b["per_flight"].get(f)
            if pa is None or pb is None or int(pa["n"]) != int(pb["n"]):
                flights[f] = {"n_mismatch": True}
                exact = within = False
                continue
            dk = int(pa["k"]) - int(pb["k"])
            flights[f] = {"k_new": int(pa["k"]), "k_ref": int(pb["k"]), "n": int(pa["n"]), "dk": dk}
            exact &= dk == 0
            within &= abs(dk) <= PARITY_K_FRAC * int(pa["n"])
        exact &= d_f1 == 0
        within &= abs(d_f1) <= PARITY_F1_TOL
        detail[key] = {"f1_new": a["severity_macro_f1"], "f1_ref": b["severity_macro_f1"], "d_f1": d_f1,
                       "flights": flights}
    verdict = "BIREBIR" if exact else ("TOLERANS_ICINDE" if within else "TUTMADI")
    return {"verdict": verdict, "rule": f"BIREBIR: same 4-decimal F1 and same k/n per flight; TOLERANS_ICINDE: "
                                        f"|dF1| <= {PARITY_F1_TOL} per fold and |dk| <= {PARITY_K_FRAC} n per flight; "
                                        "otherwise TUTMADI (seeds 2-3 are then not run)",
            "runs": detail}


def _sd(v) -> float:
    v = np.asarray(v, float)
    return float(v.std(ddof=1)) if len(v) > 1 else 0.0


def summarise_seeds(runs: dict, folds=tuple(FOLDS), seeds=(1, 2, 3), test_ref: float = TEST_REF) -> dict:
    """ADR-0033 summaries of '<fold>_s<seed>' rows: per seed, per fold, primary M, secondary values, rule."""
    f1 = {(f, s): float(runs[f"{f}_s{s}"]["severity_macro_f1"]) for f in folds for s in seeds}
    per_seed = {}
    for s in seeds:
        v = np.array([f1[(f, s)] for f in folds])
        per_seed[str(s)] = {"median": round(float(np.median(v)), 4), "min": round(float(v.min()), 4),
                            "max": round(float(v.max()), 4)}
    per_fold = {}
    for f in folds:
        v = np.array([f1[(f, s)] for s in seeds])
        flights = sorted(runs[f"{f}_s{seeds[0]}"]["per_flight"])
        per_fold[f] = {"per_seed": {str(s): round(f1[(f, s)], 4) for s in seeds},
                       "mean": round(float(v.mean()), 4), "sd": round(_sd(v), 4),
                       "range": round(float(v.max() - v.min()), 4),
                       "near_chance": bool(v.mean() <= CHANCE_NEAR),
                       "per_flight_accuracy": {
                           fl: {"mean": round(float(np.mean([runs[f"{f}_s{s}"]["per_flight"][fl]["p"] for s in seeds])), 4),
                                "sd": round(_sd([runs[f"{f}_s{s}"]["per_flight"][fl]["p"] for s in seeds]), 4)}
                           for fl in flights}}
    means = np.array([per_fold[f]["mean"] for f in folds])
    m = round(float(np.median(means)), 4)
    seed_medians = [per_seed[str(s)]["median"] for s in seeds]
    all_v = np.array(list(f1.values()))
    max_range = max(per_fold[f]["range"] for f in folds)
    if m <= K1_MAX:
        rule = "K1"
    elif m >= K2_MIN:
        rule = "K2"
    else:
        rule = "K3"
    return {
        "per_seed": per_seed, "per_fold": per_fold,
        "primary_M_median_of_seed_means": m,
        "seed_medians_mean": round(float(np.mean(seed_medians)), 4), "seed_medians_sd": round(_sd(seed_medians), 4),
        "all_runs_mean": round(float(all_v.mean()), 4), "all_runs_sd": round(_sd(all_v), 4),
        "all_runs_min": round(float(all_v.min()), 4), "all_runs_max": round(float(all_v.max()), 4),
        "n_runs": int(len(all_v)), "folds_with_mean_ge_test": int((means >= test_ref).sum()),
        "max_fold_seed_range": round(float(max_range), 4), "fold_of_max_range": max(folds, key=lambda f: per_fold[f]["range"]),
        "large_seed_variability_note": bool(max_range > RANGE_NOTE),
        "rule_outcome": rule,
        "rule": f"M <= {K1_MAX}: K1 (single-seed reading holds: weak cross-motor generalisation, test {test_ref} "
                f"optimistic); M >= {K2_MIN}: K2 (single seed was too pessimistic); otherwise K3 (intermediate). "
                f"Note if any fold seed range > {RANGE_NOTE}.",
        "test_reference_macro_f1": test_ref}


def cmd_lomo3(a) -> int:
    """ADR-0033: seed 1 first (parity vs the committed e4 runs), then seeds 2 and 3 only if parity holds."""
    t0 = time.time()
    ref = json.loads(REF_E4.read_text())["e4_lomo_severity"]
    checkpoint_paths(FOLDS, (1, 2, 3))  # all 15 checkpoints must exist before anything runs
    folds_sha = {f: json.loads((LOMO_DATA / f / "dataset_manifest.json").read_text())["splits"] for f in FOLDS}
    res = {"protocol": ADR33, "preregistration_commit": adr_commit(ADR33), "git_commit": git_commit(),
           "test_flights_used": False, "threads": a.threads, "reference_file": "benchmarks/dogrulama_2026-12-12/" + OUT_NAME,
           "reference_sha256": sha256_file(REF_E4), "fold_data_sha256": folds_sha,
           "definition": {k: ref[k] for k in ("head", "deviation")}}
    runs = e4_rows([1], a.threads)
    res["parity_seed1"] = parity_check(runs, ref["runs"])
    print("parity", res["parity_seed1"]["verdict"], flush=True)
    if res["parity_seed1"]["verdict"] == "TUTMADI":
        res.update({"runs": runs, "stopped": "seed-1 parity failed; seeds 2-3 not run (ADR-0033)",
                    "seconds": round(time.time() - t0, 1)})
        print("wrote", write_json(OUT3_NAME, res, OUT3_DIR))
        return 2
    runs.update(e4_rows([2, 3], a.threads))
    res["runs"] = {k: runs[k] for k in sorted(runs, key=lambda k: (k.split("_s")[0], int(k.split("_s")[1])))}
    res["summary"] = summarise_seeds(runs)
    res["seconds"] = round(time.time() - t0, 1)
    print("M", res["summary"]["primary_M_median_of_seed_means"], res["summary"]["rule_outcome"], flush=True)
    print("wrote", write_json(OUT3_NAME, res, OUT3_DIR))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("controls", "lomo", "lomo3"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seeds", type=lambda s: [int(v) for v in s.split(",")], default=None)
    a = ap.parse_args(argv)
    if a.command == "lomo3":
        if a.seeds is None:
            a.seeds = [1, 2, 3]
        return cmd_lomo3(a)
    if a.command == "lomo":
        # The committed seed-1 file is the ADR-0033 parity reference: never rewrite it with more seeds.
        if a.seeds is None:
            a.seeds = [1]
        if a.seeds != [1]:
            ap.error("'lomo' writes the committed seed-1 reference; use 'lomo3' for seeds 1-3 (ADR-0033)")
    t0 = time.time()
    path = OUT_DIR / OUT_NAME
    res = json.loads(path.read_text()) if path.is_file() else {}
    res.update({"protocol": "docs/adr/0020-in-domain-statistical-rigour.md (e)", "git_commit": git_commit(),
                "test_flights_used": False})
    res.update(cmd_controls(a) if a.command == "controls" else cmd_lomo(a))
    res[f"seconds_{a.command}"] = round(time.time() - t0, 1)
    print("wrote", write_json(OUT_NAME, res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
