"""Learn-and-monitor layer on the unseen motor (pre-registered: docs/adr/0035-learn-monitor-unseen-motor.md).

For each ADR-0020 LOMO fold f: the device baseline (ADR-0009 fixed settings: bands, 20 s, q99.5 x 1.5, k=4,
stride 32) is learned on the first 20 s of valid, non-idle windows of the paired healthy flight P(f); the rest of
P(f) is the held-out healthy set, FAULT_f_5 + FAULT_f_10 the faulty set, the other non-test healthy flights the
flight-identity control. Compared with the CNN trained without that motor (committed LOMO confusion matrices,
seeds 1-3). The test flights and test-seti/ are never loaded (asserted). No training, no tuning.

nice -n 10 python -m training.learn_monitor_lomo [--no-clf-auroc] [--threads 2]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from training.rigour_common import (FOLDS, LOMO_DATA, adr_commit, assert_no_test, git_commit, lomo_run_dir,  # noqa: E402
                                    prop, sha256_file, write_json)

ADR = "docs/adr/0035-learn-monitor-unseen-motor.md"
OUT_DIR = ROOT / "benchmarks" / "dogrulama_2026-12-18" / "ogren_izle_lomo"
HEALTHY_NONTEST = ("NO_FAULT1", "NO_FAULT2", "NO_FAULT3", "NO_FAULT4")
CLF_SEED1 = ROOT / "benchmarks" / "dogrulama_2026-12-12" / "lomo_cv.json"
CLF_SEED23 = ROOT / "benchmarks" / "dogrulama_2026-12-14" / "lomo_cnn_tohum_1_3.json"
SEEDS = (1, 2, 3)
# decision rule (ADR-0035, fixed before any result)
AUROC_MIN = 0.70
FOLDS_BETTER_MIN = 4
CTRL_GAP_MIN = 0.10


# --------------------------------------------------------------------------- pure helpers (unit tested)


def fold_flights(fold: str) -> Dict[str, object]:
    """Paired healthy flight, faulty flights and control healthy flights of a fold (ADR-0020 (a) folds)."""
    paired = FOLDS[fold]
    out = {"paired_healthy": paired, "faulty": [f"FAULT_{fold}_5", f"FAULT_{fold}_10"],
           "control_healthy": [f for f in HEALTHY_NONTEST if f != paired]}
    assert_no_test([paired, *out["faulty"], *out["control_healthy"]])
    return out


def balanced_from_confusion(cm: Sequence[Sequence[int]]) -> Dict[str, float]:
    """3-class confusion (rows true normal / vibration / impact, cols predicted). Real rows only.
    Detected = predicted not normal. Returns TPR, TNR, balanced = (TPR + TNR) / 2."""
    c = np.asarray(cm, dtype=np.int64)
    n_h, n_f = int(c[0].sum()), int(c[1].sum())
    tnr = float(c[0, 0]) / n_h
    tpr = float(c[1, 1:].sum()) / n_f
    return {"tpr": tpr, "tnr": tnr, "balanced": (tpr + tnr) / 2.0, "n_healthy": n_h, "n_faulty": n_f}


def rates_at_threshold(neg: np.ndarray, pos: np.ndarray, thr: float) -> Dict[str, object]:
    """Window-level detection / false-alarm at the baseline's own threshold (score > thr), balanced detection."""
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    k_fa, k_dr = int((neg > thr).sum()), int((pos > thr).sum())
    far, dr = k_fa / len(neg), k_dr / len(pos)
    return {"detection": prop(k_dr, len(pos)), "false_alarm": prop(k_fa, len(neg)),
            "balanced": round((dr + 1.0 - far) / 2.0, 4)}


def decide(rows: Dict[str, Dict[str, float]]) -> Dict[str, object]:
    """rows[fold] = {auroc, bal_det, bal_clf, auroc_ctrl, bal_x}. ADR-0035 decision rule."""
    folds = sorted(rows)
    mean_auroc = float(np.mean([rows[f]["auroc"] for f in folds]))
    better = [f for f in folds if rows[f]["bal_det"] > rows[f]["bal_clf"]]
    c1 = mean_auroc >= AUROC_MIN - 1e-12
    c2 = len(better) >= FOLDS_BETTER_MIN
    out: Dict[str, object] = {"mean_auroc": round(mean_auroc, 4), "c1_mean_auroc_ge_0.70": bool(c1),
                              "folds_bal_det_gt_bal_clf": better, "c2_at_least_4_of_5": bool(c2)}
    gap = float(np.mean([rows[f]["auroc"] - rows[f]["auroc_ctrl"] for f in folds]))
    better_x = [f for f in folds if rows[f]["bal_x"] > rows[f]["bal_clf"]]
    q1 = gap >= CTRL_GAP_MIN - 1e-12
    q2 = len(better_x) >= FOLDS_BETTER_MIN
    out.update({"mean_auroc_minus_ctrl": round(gap, 4), "q1_gap_ge_0.10": bool(q1),
                "folds_bal_x_gt_bal_clf": better_x, "q2_at_least_4_of_5": bool(q2)})
    if not (c1 and c2):
        out["verdict"] = "DESTEKLENMEDI"
    elif q1 and q2:
        out["verdict"] = "DESTEKLENDI_ARIZAYA_OZGU"
    else:
        out["verdict"] = "DESTEKLENDI_UCUS_KIMLIGIYLE_KARISIK"
    return out


def mean_sd(v: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(v, float)
    return {"mean": round(float(a.mean()), 4), "sd": round(float(a.std(ddof=1)), 4) if len(a) > 1 else None,
            "min": round(float(a.min()), 4), "max": round(float(a.max()), 4)}


# --------------------------------------------------------------------------- classifier side


def classifier_confusions() -> Dict[str, Dict[int, List[List[int]]]]:
    s1 = json.loads(CLF_SEED1.read_text())["runs"]
    s23 = json.loads(CLF_SEED23.read_text())["runs"]
    out: Dict[str, Dict[int, List[List[int]]]] = {}
    for f in FOLDS:
        out[f] = {1: s1[f"{f}_s1"]["last"]["confusion_3class"], 2: s23[f"{f}_s2"]["confusion_3class"],
                  3: s23[f"{f}_s3"]["confusion_3class"]}
    return out


def classifier_auroc(fold: str, confs: Dict[int, List[List[int]]], threads: int) -> Dict[str, object]:
    """Secondary: window AUROC of 1 - p(normal) on the fold's real val windows; parity with the committed
    confusion matrix (all three seeds) is checked first."""
    import torch

    from training.cv_lomo import load_model, predict_proba
    from training.rigour_common import confusion
    from training.validate_baseline import auroc

    torch.set_num_threads(threads)
    d = np.load(LOMO_DATA / fold / "val.npz", allow_pickle=False)
    assert_no_test(d["g"])
    x, y = d["x"], d["y"]
    real = y != 2
    out: Dict[str, object] = {"per_seed": {}}
    for s in SEEDS:
        ck = lomo_run_dir(fold, s) / "last.pt"
        model, meta = load_model(ck)
        pr = predict_proba(model, meta, x)
        cm = confusion(y, pr.argmax(1)).tolist()
        parity = cm == confs[s]
        out["per_seed"][s] = {"checkpoint": f"{ck.parent.parent.name}/{ck.parent.name}/last.pt",
                              "checkpoint_sha256": sha256_file(ck), "confusion_parity": bool(parity),
                              "auroc": round(auroc(1.0 - pr[real & (y == 0), 0], 1.0 - pr[real & (y == 1), 0]), 4)
                              if parity else None}
    vals = [v["auroc"] for v in out["per_seed"].values() if v["auroc"] is not None]
    out["mean_auroc"] = round(float(np.mean(vals)), 4) if len(vals) == len(SEEDS) else None
    return out


# --------------------------------------------------------------------------- detector side


def run_detector(threads_unused: int = 1) -> Dict[str, object]:
    from tiny_aero.contracts import ModelManifest
    from training.validate_baseline import LEARN_S, Windows, auroc, compute_features, evaluate, learn
    from training.validate_monitor import flight_stream

    cfg = json.loads((ROOT / "training/configs/dataset_375hz.json").read_text())
    raw = Path(cfg["raw_dir"]).expanduser()
    idle_gate = ModelManifest.load(ROOT / "model" / "manifest.json").idle_gate
    needed = sorted({f for fold in FOLDS for v in fold_flights(fold).values()
                     for f in ([v] if isinstance(v, str) else v)})
    assert_no_test(needed)
    streams = {f: Windows(*flight_stream(raw, f, cfg), idle_gate) for f in needed}
    stream_info = {f: {"windows": len(w), "invalid": int((~w.valid).sum()), "idle": int(w.idle.sum()),
                       "duration_s": round(float(w.t_end[-1] - w.t_start[0]), 2)} for f, w in streams.items()}

    def score(b, f, idx=None):
        w = streams[f]
        idx = np.arange(len(w)) if idx is None else idx
        r = evaluate(b, w, compute_features(w, "bands", None), idx)
        sc = r.pop("_scores")
        return sc, r

    res = {}
    for fold in FOLDS:
        fl = fold_flights(fold)
        wl = streams[fl["paired_healthy"]]
        b, last = learn(wl, "bands", None, LEARN_S, idle_gate, meta={"learned_on": fl["paired_healthy"]})
        t_l = float(wl.t_end[last])
        rem = np.where(wl.t_start >= t_l)[0]
        neg, neg_r = score(b, fl["paired_healthy"], rem)
        pos_parts, per_flight = [], {f"{fl['paired_healthy']} (kalan)": {"role": "heldout_healthy", **neg_r}}
        for f in fl["faulty"]:
            sc, r = score(b, f)
            pos_parts.append(sc)
            per_flight[f] = {"role": "faulty", **r, "window_detection": prop(int((sc > b.threshold).sum()), len(sc))}
        ctrl_parts = []
        for f in fl["control_healthy"]:
            sc, r = score(b, f)
            ctrl_parts.append(sc)
            per_flight[f] = {"role": "control_healthy", **r,
                             "window_false_alarm": prop(int((sc > b.threshold).sum()), len(sc))}
        pos, ctrl = np.concatenate(pos_parts), np.concatenate(ctrl_parts)
        at = rates_at_threshold(neg, pos, b.threshold)
        atx = rates_at_threshold(ctrl, pos, b.threshold)
        res[fold] = {**fl, "learn": {"windows": b.n_windows, "learned_s": round(b.learn_seconds, 2),
                                     "t_learn_end_s": round(t_l, 2), "threshold": round(b.threshold, 4),
                                     "shrinkage": round(float(b.shrinkage or 0), 4)},
                     "n": {"heldout_healthy": int(len(neg)), "faulty": int(len(pos)), "control": int(len(ctrl))},
                     "auroc": round(auroc(neg, pos), 4), "at_threshold": at,
                     "auroc_ctrl": round(auroc(neg, ctrl), 4),
                     "auroc_ctrl_vs_faulty_info": round(auroc(ctrl, pos), 4),
                     "at_threshold_cross_flight": {"false_alarm": atx["false_alarm"], "balanced": atx["balanced"]},
                     "flights": per_flight}
        print(f"{fold}: AUROC {res[fold]['auroc']} ctrl {res[fold]['auroc_ctrl']} DR {at['detection']['p']} "
              f"FAR {at['false_alarm']['p']} BAL {at['balanced']} BALx {atx['balanced']}", flush=True)
    return {"streams": stream_info, "folds": res}


def write_readme(res: Dict[str, object]) -> None:
    d = res["decision"]
    lines = ["# Öğren ve izle, görülmemiş motor (LOMO) — ADR-0035", "",
             f"Ön kayıt: [`{ADR}`](../../../{ADR}) (commit `{res['adr_preregistration_commit'][:7]}`). "
             f"Kod commit'i `{res['git_commit'][:12]}`. Test uçuşları yüklenmedi (`test_flights_used: false`). "
             "Komut: `nice -n 10 python -m training.learn_monitor_lomo`.", "",
             f"**Karar: {d['verdict']}** (ortalama AUROC {d['mean_auroc']}; BAL_det > BAL_clf olan katlar "
             f"{len(d['folds_bal_det_gt_bal_clf'])}/5; uçuş kimliği farkı {d['mean_auroc_minus_ctrl']}).", "",
             "| Kat | AUROC (kalan ↔ arızalı) | AUROC_ctrl (kalan ↔ başka sağlam) | Tespit (eşikte) | Yanlış alarm (kalan) | "
             "BAL_det | Yanlış alarm (başka sağlam) | BAL_x | BAL_clf (CNN, 3 tohum ort.) | CNN AUROC (3 tohum ort.) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for f, r in res["detector"]["folds"].items():
        c = res["classifier"][f]
        lines.append(f"| {f} | {r['auroc']} | {r['auroc_ctrl']} | {r['at_threshold']['detection']['p']} | "
                     f"{r['at_threshold']['false_alarm']['p']} | {r['at_threshold']['balanced']} | "
                     f"{r['at_threshold_cross_flight']['false_alarm']['p']} | {r['at_threshold_cross_flight']['balanced']} | "
                     f"{c['balanced_mean']} | {c.get('auroc', {}).get('mean_auroc')} |")
    lines += ["", "Tanımlar ve sınırlar ADR-0035'tedir. M1 ve M6 aynı sağlam uçuşu (NO_FAULT1) paylaşır. "
              "Pencere kümeleri farklıdır (taban: IMU 0, adım 32, öğrenilen 20 s hariç; CNN: `val.npz`).", ""]
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-clf-auroc", action="store_true", help="skip the secondary classifier AUROC")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    t0 = time.time()
    det = run_detector()
    confs = classifier_confusions()
    clf = {}
    for f in FOLDS:
        per = {s: balanced_from_confusion(confs[f][s]) for s in SEEDS}
        clf[f] = {"per_seed": {s: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()}
                               for s, p in per.items()},
                  "balanced_mean": round(float(np.mean([p["balanced"] for p in per.values()])), 4),
                  "balanced": mean_sd([p["balanced"] for p in per.values()])}
        if not a.no_clf_auroc:
            clf[f]["auroc"] = classifier_auroc(f, confs[f], a.threads)
        print(f"{f}: CNN BAL {clf[f]['balanced_mean']} AUROC {clf[f].get('auroc', {}).get('mean_auroc')}", flush=True)
    rows = {f: {"auroc": det["folds"][f]["auroc"], "bal_det": det["folds"][f]["at_threshold"]["balanced"],
                "bal_clf": clf[f]["balanced_mean"], "auroc_ctrl": det["folds"][f]["auroc_ctrl"],
                "bal_x": det["folds"][f]["at_threshold_cross_flight"]["balanced"]} for f in FOLDS}
    res = {"protocol": ADR, "adr_preregistration_commit": adr_commit(ADR), "git_commit": git_commit(),
           "test_flights_used": False, "feature_kind": "bands", "learn_s": 20.0, "quantile": 0.995,
           "multiplier": 1.5, "k": 4, "stride": 32, "window": 128, "fs_hz": 375.0,
           "classifier_sources": [str(CLF_SEED1.relative_to(ROOT)), str(CLF_SEED23.relative_to(ROOT))],
           "detector": det, "classifier": clf, "decision_inputs": rows, "decision": decide(rows),
           "summary": {"auroc": mean_sd([r["auroc"] for r in rows.values()]),
                       "auroc_ctrl": mean_sd([r["auroc_ctrl"] for r in rows.values()]),
                       "bal_det": mean_sd([r["bal_det"] for r in rows.values()]),
                       "bal_x": mean_sd([r["bal_x"] for r in rows.values()]),
                       "bal_clf": mean_sd([r["bal_clf"] for r in rows.values()])},
           "notes": ["M1 and M6 share NO_FAULT1 (same baseline and held-out healthy windows).",
                     "Window sets differ: baseline = IMU 0 stream, stride 32, first 20 s of the paired healthy "
                     "flight excluded; classifier = lomo_375hz/<fold>/val.npz real windows (stride 64).",
                     "Detection / false alarm are window-level (score > threshold, no k debounce); episode-level "
                     "figures (k=4) are in detector.folds.<fold>.flights."],
           "seconds": round(time.time() - t0, 1)}
    write_json("ogren_izle_lomo.json", res, OUT_DIR)
    write_readme(res)
    print(json.dumps(res["decision"], indent=1))


if __name__ == "__main__":
    main()
