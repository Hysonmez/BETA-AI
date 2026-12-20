"""ADR-0028: INT8 calibration grid for the wide candidates of ADR-0026 (optional model; jury default unchanged).

Validation split for S1/S2, training split for calibration; the test split and test-seti/ are never read here.

  python -m training.int8_calib_grid sets --pkg E09w2=<pkg dir> --pkg E09w4=<pkg dir> --out <dir>
      # per candidate: calib_120.npy (ADR-0026 set, reproduced), calib_510.npy, s1.npy/_labels, s2.npy/_labels
  python -m training.int8_calib_grid sets --jury-manifest model/manifest.json --out <dir>
      # jury model S1/S2 (information only)
  python -m training.int8_calib_grid commands --sets <dir> --pkg E09w2=<pkg dir> --results <dir>
      # the run_on_host.sh command of every grid cell (S1 emulation only)
  python -m training.int8_calib_grid select --results <dir> --sets <sets dir> --out <json>
      # rule on S1; writes the chosen (candidate, config) and nothing about S2
  python -m training.int8_calib_grid confirm --results <dir> --sets <sets dir> --selection <json> --out <json>
      # the single S2 look for the chosen cell

The grid, the sets and the rule are fixed in docs/adr/0028-int8-calibration-grid.md before any candidate was
compiled with them; the constants below are that protocol and must not be tuned after seeing results.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

CANDIDATES = ("E09w2", "E09w4")  # MAC order (fewest first) = candidate order of the rule (as ADR-0026)
AGREEMENT_MIN = 0.99  # S1 selection and S2 confirmation (emulated INT8 vs FP32 argmax agreement)
BOARD_AGREEMENT_MIN = 0.98  # rule D, unchanged from ADR-0026

# Calibration (TRAIN split only): training/package_model.py recipe (default_rng(7); per class 0 and 1 drawn
# without replacement, then per_class impact injections on random train windows, normalised, shuffled).
CALIB_SEED = 7
CALIB_PER_CLASS_ADR26 = 40  # -> 120 windows, the ADR-0026 file (reproduced byte for byte)
CALIB_PER_CLASS_G1 = 170  # -> 510 windows
# S1 = val_emul_258 (training/make_val_emul.py: default_rng(11), 86 validation windows per class).
# S2 = 170 per class from the validation windows NOT in S1, default_rng(28), per class in class order.
S2_SEED = 28
S2_PER_CLASS = 170

# TIDL layer output names (verified on an untrained probe of the same architecture: names must be the
# TIDL layer outputs, i.e. the Relu outputs of the fused Conv+Relu layers and "logits" of the Gemm).
CONV_OUT = ["/features/features.%d/act/Relu_output_0" % i for i in range(3)]
LINEAR_OUT = "logits"

COMMON = {"iterations": 5, "accuracy_level": 1, "tensor_bits": 8, "calib": "calib_120", "frames": 64, "opts": {}}
G1 = {"iterations": 25, "accuracy_level": 1, "tensor_bits": 8, "calib": "calib_510", "frames": 510, "opts": {}}


def _mixed(names: Sequence[str]) -> Dict[str, str]:
    v = ",".join(names)
    return {"advanced_options:output_feature_16bit_names_list": v, "advanced_options:params_16bit_names_list": v}


GRID: Dict[str, Dict[str, Any]] = {
    "G0": dict(COMMON, n16=0, note="ADR-0026 baseline reproduced"),
    "G1": dict(G1, n16=0, note="510 calibration frames, 25 bias-calibration iterations"),
    "G2": dict(G1, n16=0, accuracy_level=9, note="G1 + per-channel weights",
               opts={"advanced_options:activation_clipping": 1, "advanced_options:weight_clipping": 1,
                     "advanced_options:bias_calibration": 1, "advanced_options:channel_wise_quantization": 1}),
    "G3": dict(G1, n16=2, note="G1 + first conv and final linear 16-bit (features + params)",
               opts=_mixed([CONV_OUT[0], LINEAR_OUT])),
    "G4": dict(G1, n16=4, note="G1 + all three convs and the linear 16-bit (features + params)",
               opts=_mixed(CONV_OUT + [LINEAR_OUT])),
    "G5": dict(G1, n16=99, tensor_bits=16, note="G1 + tensor_bits=16 (every layer 16-bit)"),
}
FULL_16 = 99  # sentinel layer count for tensor_bits=16 (sorts after any mixed config)


def cell(cand: str, cfg: str) -> str:
    return f"adr28_{cand}_{cfg}"


# ------------------------------------------------------------------------------------------ data sets
def build_calib(train_npz: Path, manifest: Dict[str, Any], per_class: int, seed: int = CALIB_SEED) -> np.ndarray:
    """training/package_model.py calibration recipe, parameterised only by per_class (TRAIN split only)."""
    from tiny_aero.preprocessing import batch_to_input
    from training.prepare_data import inject_impact

    d = np.load(train_npz)
    x, y = d["x"], d["y"]
    rng = np.random.default_rng(seed)
    sel: List[int] = []
    for k in (0, 1):
        idx = np.where(y == k)[0]
        sel += rng.choice(idx, size=min(per_class, len(idx)), replace=False).tolist()
    xs = [x[i] for i in sel]
    for j in rng.choice(len(x), size=per_class, replace=False):
        xs.append(inject_impact(x[j], rng, float(manifest["sample_rate_hz"]))[0])
    xs = np.stack(xs)
    mean = np.asarray(manifest["norm_mean"], np.float32)
    std = np.asarray(manifest["norm_std"], np.float32)
    xn = batch_to_input(xs, mean, std, bool(manifest.get("accel_dc_removal", False)))
    rng.shuffle(xn)
    return xn


def s1_indices(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Validation indices of val_emul_258 (same draw as training/make_val_emul.py)."""
    from training.make_val_emul import PER_CLASS, SEED

    rng = np.random.default_rng(SEED)
    return np.concatenate([rng.choice(np.where(y == k)[0], PER_CLASS, replace=False) for k in range(n_classes)])


def s2_indices(y: np.ndarray, n_classes: int, s1: np.ndarray, per_class: int = S2_PER_CLASS,
               seed: int = S2_SEED) -> np.ndarray:
    """Confirmation set: per class, per_class validation indices not in S1, default_rng(seed), class order."""
    taken = set(int(i) for i in s1)
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_classes):
        pool = np.array([i for i in np.where(y == k)[0] if int(i) not in taken])
        out.append(rng.choice(pool, per_class, replace=False))
    idx = np.concatenate(out)
    assert not (set(int(i) for i in idx) & taken)
    return idx


def build_sets(val_npz: Path, manifest: Dict[str, Any]) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    from tiny_aero.preprocessing import batch_to_input

    v = np.load(val_npz)
    y = v["y"]
    k = len(manifest["classes"])
    i1 = s1_indices(y, k)
    i2 = s2_indices(y, k, i1)
    mean, std = np.asarray(manifest["norm_mean"]), np.asarray(manifest["norm_std"])
    dc = bool(manifest.get("accel_dc_removal", False))
    return {name: (batch_to_input(v["x"][idx], mean, std, dc), y[idx], idx) for name, idx in (("s1", i1), ("s2", i2))}


# ------------------------------------------------------------------------------------------ compile options
def compile_args(cfg: str) -> Dict[str, Any]:
    """run_on_host.sh arguments of one grid config: frames, tensor bits, COMPILE_ARGS, calibration set."""
    g = GRID[cfg]
    parts = ["--iterations", str(g["iterations"]), "--accuracy-level", str(g["accuracy_level"])]
    for k, v in g["opts"].items():
        parts += ["--opt", f"{k}={v}"]
    return {"frames": g["frames"], "tensor_bits": g["tensor_bits"], "compile_args": " ".join(parts),
            "calib": g["calib"]}


def feature_bits(art_dir: Path) -> Dict[str, Any]:
    """Bytes per output element of each TIDL layer, from tempDir/<subgraph>/bufinfolog_0.csv (Out-Write-width / outW).

    Verification that a 16-bit option took effect; data/convert layers excluded."""
    p = next(iter(sorted(Path(art_dir).glob("tempDir/subgraph_*_tidl_net/bufinfolog_0.csv"))), None)
    if p is None:
        return {"available": False}
    rows = list(csv.reader(p.read_text(errors="replace").splitlines()))
    h = [c.strip() for c in rows[0]]
    it, iw, ow = h.index("Type"), h.index("outW"), h.index("Out-Write-width")
    layers = []
    for r in rows[1:]:
        r = [c.strip() for c in r]
        if len(r) <= ow or not r[ow] or r[it] in ("TIDL_DataLayer", "TIDL_DataConvertLayer"):
            continue
        w, b = int(r[iw]), int(r[ow])
        if w > 0:
            layers.append({"id": int(r[0]), "type": r[it], "bytes_per_elem": b // w})
    return {"available": True, "layers": layers, "n_16bit": sum(1 for x in layers if x["bytes_per_elem"] == 2)}


# ------------------------------------------------------------------------------------------ metrics and rule
def macro_f1(y: np.ndarray, p: np.ndarray, n_classes: int) -> float:
    f = []
    for k in range(n_classes):
        tp = int(np.sum((p == k) & (y == k)))
        fp = int(np.sum((p == k) & (y != k)))
        fn = int(np.sum((p != k) & (y == k)))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def emulation_offload_ok(emulate_report: Dict[str, Any]) -> bool:
    """x86 emulation ran as 1 subgraph with every node offloaded (ep_offload may be missing or null)."""
    ep = emulate_report.get("ep_offload") or {}
    return (ep.get("subgraphs") == 1 and isinstance(ep.get("offloaded"), int)
            and ep.get("offloaded") == ep.get("total"))


def offload_ok(compile_report: Dict[str, Any], emulate_report: Dict[str, Any]) -> bool:
    return (bool(compile_report.get("success")) and compile_report.get("subgraphs") == 1
            and compile_report.get("nodes_delegated") == compile_report.get("nodes_total")
            and not compile_report.get("not_delegated_nodes")
            and emulation_offload_ok(emulate_report))


def score(result_dir: Path, prefix: str, labels: Optional[np.ndarray]) -> Dict[str, Any]:
    """Agreement (and, with labels, macro F1 of FP32 and emulated INT8) from saved outputs."""
    cpu = np.load(result_dir / f"{prefix}_cpu.npy")
    emu = np.load(result_dir / f"{prefix}_tidl.npy")
    pc, pe = cpu.argmax(1), emu.argmax(1)
    out = {"n": int(len(pc)), "agree": int(np.sum(pc == pe)), "agreement": float(np.mean(pc == pe))}
    if labels is not None:
        k = cpu.shape[1]
        out["macro_f1_fp32"] = macro_f1(labels, pc, k)
        out["macro_f1_int8_emul"] = macro_f1(labels, pe, k)
        out["delta_macro_f1"] = out["macro_f1_int8_emul"] - out["macro_f1_fp32"]
    return out


def select(cells: Dict[str, Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    """cells[cand][cfg] = {"offload_ok": bool, "s1": {"agreement": float}}.

    Per candidate, a config passes with offload_ok and S1 agreement >= AGREEMENT_MIN; among passing configs the
    fewest 16-bit layers, then the highest S1 agreement, then the lower config index. The chosen candidate is the
    first in CANDIDATES (fewest MAC) with a passing config."""
    per: Dict[str, Any] = {}
    chosen = None
    for cand in CANDIDATES:
        rows = cells.get(cand, {})
        passing = [c for c in GRID if c in rows and rows[c]["offload_ok"]
                   and rows[c]["s1"]["agreement"] >= AGREEMENT_MIN]
        best = (sorted(passing, key=lambda c: (GRID[c]["n16"], -rows[c]["s1"]["agreement"], list(GRID).index(c)))[0]
                if passing else None)
        per[cand] = {"passing": passing, "best": best}
        if chosen is None and best is not None:
            chosen = {"candidate": cand, "config": best}
    return {"per_candidate": per, "chosen": chosen}


def confirm(s2: Dict[str, Any]) -> bool:
    return s2["agreement"] >= AGREEMENT_MIN


# ------------------------------------------------------------------------------------------ CLI
def _kv(items: Sequence[str]) -> Dict[str, Path]:
    return {k: Path(v).expanduser() for k, v in (s.split("=", 1) for s in items)}


def _save(out: Path, name: str, a: np.ndarray) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{name}.npy", a)


def cmd_sets(a: argparse.Namespace) -> None:
    from training.wide_model import sha256_file

    out = Path(a.out).expanduser()
    summary: Dict[str, Any] = {}
    targets = {c: p / "manifest.json" for c, p in _kv(a.pkg).items()}
    if a.jury_manifest:
        targets["jury"] = Path(a.jury_manifest)
    for name, mpath in targets.items():
        m = json.loads(mpath.read_text())
        d = out / name
        s = build_sets(Path(a.val).expanduser(), m)
        for k, (x, y, idx) in s.items():
            _save(d, k, x)
            _save(d, k + "_labels", y)
            _save(d, k + "_val_idx", idx)
        summary[name] = {k: {"n": int(len(s[k][1])), "per_class": np.bincount(s[k][1]).tolist(),
                             "sha256": sha256_file(d / f"{k}.npy")} for k in s}
        if name != "jury":
            for tag, pc in (("calib_120", CALIB_PER_CLASS_ADR26), ("calib_510", CALIB_PER_CLASS_G1)):
                _save(d, tag, build_calib(Path(a.train).expanduser(), m, pc))
                summary[name][tag] = {"n": 3 * pc, "sha256": sha256_file(d / f"{tag}.npy")}
        summary[name]["s1_s2_overlap"] = len(set(s["s1"][2].tolist()) & set(s["s2"][2].tolist()))
    print(json.dumps(summary, indent=2))


def cmd_commands(a: argparse.Namespace) -> None:
    sets = Path(a.sets).expanduser()
    for cand, pkg in _kv(a.pkg).items():
        for cfg in GRID:
            c = compile_args(cfg)
            print(f'RUN_NAME={cell(cand, cfg)} COMPILE_ARGS="{c["compile_args"]}" EMU_ARGS="--save-outputs s1" '
                  f'training/tidl/run_on_host.sh {pkg}/tinymotionnet.onnx {sets}/{cand}/{c["calib"]}.npy '
                  f'{Path(a.results).expanduser()}/{cand}/{cfg} {c["frames"]} {c["tensor_bits"]} {sets}/{cand}/s1.npy')


def _cells(results: Path, sets: Path) -> Dict[str, Dict[str, Dict[str, Any]]]:
    cells: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for cand in CANDIDATES:
        lab = np.load(sets / cand / "s1_labels.npy")
        for cfg in GRID:
            d = results / cand / cfg
            if not (d / "compile_report.json").exists():
                continue
            cr = json.loads((d / "compile_report.json").read_text())
            er = json.loads((d / "emulate_report.json").read_text()) if (d / "emulate_report.json").exists() else {}
            row = {"offload_ok": offload_ok(cr, er) if er else False,
                   "subgraphs": cr.get("subgraphs"), "nodes": f'{cr.get("nodes_delegated")}/{cr.get("nodes_total")}',
                   "ep_offload": er.get("ep_offload"), "n16_planned": GRID[cfg]["n16"],
                   "feature_bits": feature_bits(d / "artifacts"),
                   "calibration_accuracy_level_log": _log_value(d / "compile.log", "tidl_calibration_accuracy_level"),
                   "options": cr.get("options"), "calibration": cr.get("calibration"),
                   "net_bin_bytes": next((x["bytes"] for x in cr.get("artifacts", [])
                                          if x["path"].endswith("_tidl_net.bin") and "/" not in x["path"]), None),
                   "s1": score(d, "s1", lab) if (d / "s1_cpu.npy").exists() else {"agreement": -1.0}}
            cells.setdefault(cand, {})[cfg] = row
    return cells


def _log_value(p: Path, key: str) -> Optional[str]:
    if not p.exists():
        return None
    for ln in p.read_text(errors="replace").splitlines():
        if ln.startswith(key):
            return ln.split("=", 1)[1].strip()
    return None


def cmd_select(a: argparse.Namespace) -> None:
    cells = _cells(Path(a.results).expanduser(), Path(a.sets).expanduser())
    res = {"adr": "docs/adr/0028-int8-calibration-grid.md", "agreement_min": AGREEMENT_MIN,
           "grid": {k: {kk: vv for kk, vv in g.items()} for k, g in GRID.items()},
           "cells": cells, **select(cells)}
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"per_candidate": res["per_candidate"], "chosen": res["chosen"]}, indent=1))


def cmd_confirm(a: argparse.Namespace) -> None:
    sel = json.loads(Path(a.selection).read_text())
    ch = sel["chosen"]
    if ch is None:
        raise SystemExit("no chosen cell: nothing to confirm (result negative)")
    d = Path(a.results).expanduser() / ch["candidate"] / ch["config"]
    lab = np.load(Path(a.sets).expanduser() / ch["candidate"] / "s2_labels.npy")
    s2 = score(d, "s2", lab)
    er = json.loads((d / "emulate_s2_report.json").read_text())
    res = {"adr": "docs/adr/0028-int8-calibration-grid.md", "chosen": ch, "s2": s2,
           "ep_offload_s2": er.get("ep_offload"), "agreement_min": AGREEMENT_MIN,
           "confirmed": confirm(s2) and emulation_offload_ok(er)}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sets")
    p.add_argument("--pkg", action="append", default=[], metavar="CAND=DIR")
    p.add_argument("--jury-manifest")
    p.add_argument("--train", default="~/code/tiny-aero-data/processed/uavfd_375hz_w128/train.npz")
    p.add_argument("--val", default="~/code/tiny-aero-data/processed/uavfd_375hz_w128/val.npz")
    p.add_argument("--out", required=True)
    p = sub.add_parser("commands")
    p.add_argument("--pkg", action="append", default=[], metavar="CAND=DIR")
    p.add_argument("--sets", required=True)
    p.add_argument("--results", required=True)
    for name in ("select", "confirm"):
        p = sub.add_parser(name)
        p.add_argument("--results", required=True)
        p.add_argument("--sets", required=True)
        p.add_argument("--out", required=True)
        if name == "confirm":
            p.add_argument("--selection", required=True)
    a = ap.parse_args(argv)
    {"sets": cmd_sets, "commands": cmd_commands, "select": cmd_select, "confirm": cmd_confirm}[a.cmd](a)


if __name__ == "__main__":
    main()
