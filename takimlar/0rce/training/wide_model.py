"""ADR-0026: a wider TinyMotionNet that could justify the accelerator (optional model; jury default unchanged).

Validation split only; the test split and test-seti/ are never read here.

  python -m training.wide_model reference [--runs runs] [--out <json>]       # E08yfw reference + thresholds
  python -m training.wide_model evaluate --runs <dir> --robustness <json> \
      --compile E09w2=<compile dir> --compile E09w4=<compile dir> --out <json>   # rules A, B (not run), C
  python -m training.wide_model bundle --model-dir <packaged dir> --val <val.npz> --out <dir> \
      --manifest-out <json>                                                    # board bundle + SHA256 list

The rule (thresholds, what is measured) is fixed in docs/adr/0026-wide-model-accelerator.md before any
candidate was trained; the constants below are that rule and must not be tuned after seeing results.
Rule D (board) is evaluated on the board by scripts/wide_model_check.py.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import statistics
import sys
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

REFERENCE_EXP = "E08yfw"
CANDIDATES = ("E09w2", "E09w4")  # in MAC order (fewest first): selection order of the rule
SEEDS = (1, 2, 3)
ROBUST_MARGIN = 0.01  # rule A: flip180x and rot_random mean >= reference mean - 0.01
LOMO_REF_MEDIAN = 0.7327  # rule B (optional, not run in this study): median of seed means, 2-class view
LOMO_MARGIN = 0.02
EMUL_AGREEMENT_MIN = 0.99  # rule C
BOARD_AGREEMENT_MIN = 0.98  # rule D (board, scripts/wide_model_check.py)
VAL_EMUL_SEED = 11  # training/make_val_emul.py: 86 validation windows per class
VAL_EMUL_PER_CLASS = 86
BUNDLE_NAME = "wide_model_bundle"
BENCH = ROOT / "benchmarks" / "dogrulama_2026-12-16" / "genis_model"


def _mean(v: Sequence[float]) -> float:
    return float(statistics.fmean(v))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------ rule A inputs
def seed_table(runs: Path, exp: str, robustness: Dict[str, Any], seeds: Sequence[int] = SEEDS) -> Dict[str, Any]:
    """Per-seed validation macro F1 (run.json) and robustness (training/robustness.py output) + 3-seed means."""
    rows = []
    for s in seeds:
        name = f"{exp}_s{s}"
        rj = json.loads((runs / name / "run.json").read_text())
        rb = robustness.get(name) or {}
        rows.append({"seed": s, "run": name, "val_macro_f1": float(rj["val"]["macro_f1"]),
                     "flip180x_macro_f1": rb.get("flip180x_macro_f1"),
                     "rot_random_macro_f1": rb.get("rot_random_macro_f1"),
                     "macs": int(rj["macs"]), "params": int(rj["params"]), "best_epoch": int(rj["best_epoch"]),
                     "train_seconds": float(rj["train_seconds"]), "checkpoint_sha256": rj.get("checkpoint_sha256"),
                     "dataset_sha256": rj.get("dataset_sha256")})
    out: Dict[str, Any] = {"experiment": exp, "seeds": rows}
    for k in ("val_macro_f1", "flip180x_macro_f1", "rot_random_macro_f1"):
        vals = [r[k] for r in rows]
        out[f"{k}_mean"] = _mean(vals) if all(isinstance(v, float) for v in vals) else None
    best = max(rows, key=lambda r: r["val_macro_f1"])
    out["best_val_seed"] = best["seed"]
    return out


def thresholds(ref: Dict[str, Any]) -> Dict[str, float]:
    return {"val_macro_f1_mean_min": ref["val_macro_f1_mean"],
            "flip180x_macro_f1_mean_min": ref["flip180x_macro_f1_mean"] - ROBUST_MARGIN,
            "rot_random_macro_f1_mean_min": ref["rot_random_macro_f1_mean"] - ROBUST_MARGIN}


def rule_a(cand: Dict[str, Any], thr: Dict[str, float]) -> Dict[str, Any]:
    checks = {}
    for k in ("val_macro_f1", "flip180x_macro_f1", "rot_random_macro_f1"):
        v, t = cand.get(f"{k}_mean"), thr[f"{k}_mean_min"]
        checks[k] = {"deger": v, "esik": t, "gecti": bool(v is not None and v >= t)}
    return {"kontroller": checks, "gecti": all(c["gecti"] for c in checks.values())}


# ------------------------------------------------------------------------------------------ rule C
def rule_c(compile_report: Optional[Dict[str, Any]], emulate_report: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """All nodes on C7x, exactly one subgraph, emulated INT8 vs FP32 argmax agreement >= 0.99."""
    if not compile_report or not emulate_report:
        return {"gecti": False, "neden": "derleme ya da emülasyon raporu yok"}
    sub = compile_report.get("subgraphs")
    dele, tot = compile_report.get("nodes_delegated"), compile_report.get("nodes_total")
    ep = emulate_report.get("ep_offload") or {}
    agree = emulate_report.get("argmax_agreement")
    checks = {
        "tek_altgraf": {"deger": sub, "gecti": sub == 1},
        "tum_dugumler_c7x": {"deger": f"{dele}/{tot}", "gecti": bool(tot) and dele == tot
                             and not compile_report.get("not_delegated_nodes")},
        "emulasyon_altgraf": {"deger": ep, "gecti": bool(ep) and ep.get("subgraphs") == 1
                              and ep.get("offloaded") == ep.get("total")},
        "argmax_uyumu": {"deger": agree, "esik": EMUL_AGREEMENT_MIN, "n": emulate_report.get("n"),
                         "gecti": isinstance(agree, (int, float)) and agree >= EMUL_AGREEMENT_MIN},
    }
    return {"kontroller": checks, "gecti": all(c["gecti"] for c in checks.values())}


def select(results: Dict[str, Dict[str, Any]], order: Sequence[str] = CANDIDATES) -> Optional[str]:
    """Fewest-MAC candidate that passes A and C (B not run: does not enter); None = negative result."""
    for exp in order:
        r = results.get(exp) or {}
        if (r.get("A") or {}).get("gecti") and (r.get("C") or {}).get("gecti"):
            return exp
    return None


def _load_json(p: Optional[Path]) -> Optional[Dict[str, Any]]:
    return json.loads(p.read_text()) if p and p.is_file() else None


def cmd_reference(a) -> int:
    rob = json.loads((a.runs / "robustness.json").read_text())
    ref = seed_table(a.runs, REFERENCE_EXP, rob)
    out = {"adr": "docs/adr/0026-wide-model-accelerator.md", "referans": ref, "esikler": thresholds(ref),
           "kaynak": {"run_json": f"runs/{REFERENCE_EXP}_s<1,2,3>/run.json", "robustness": "runs/robustness.json"},
           "not": "doğrulama bölmesi; test kullanılmadı"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(out["esikler"], indent=1))
    return 0


def cmd_evaluate(a) -> int:
    ref_doc = json.loads(a.reference.read_text())
    thr = ref_doc["esikler"]
    rob = json.loads(a.robustness.read_text())
    comp = dict(c.split("=", 1) for c in a.compile)
    res: Dict[str, Any] = {}
    for exp in CANDIDATES:
        try:
            tab = seed_table(a.runs, exp, rob)
        except FileNotFoundError as exc:
            res[exp] = {"durum": "eksik", "neden": str(exc)}
            continue
        cdir = Path(comp[exp]) if exp in comp else None
        cr = _load_json(cdir / "compile_report.json") if cdir else None
        er = _load_json(cdir / "emulate_report.json") if cdir else None
        res[exp] = {"tohumlar": tab, "A": rule_a(tab, thr),
                    "B": {"durum": "koşulmadı", "gecti": None, "not": "ADR-0026: LOMO bu çalışmada koşulmaz"},
                    "C": rule_c(cr, er), "paketlenen_tohum": tab["best_val_seed"],
                    "derleme_ozeti": None if not cr else {k: cr.get(k) for k in (
                        "subgraphs", "nodes_delegated", "nodes_total", "not_delegated_nodes")}}
    chosen = select(res)
    out = {"adr": "docs/adr/0026-wide-model-accelerator.md", "esikler": thr, "adaylar": res, "secilen": chosen,
           "sonuc": ("A–C geçti: isteğe bağlı model klasörü; jüri varsayılanı değişmez; D kartta bekliyor"
                     if chosen else "olumsuz: hiçbir aday A ve C'yi birlikte geçmedi; model klasörü eklenmez"),
           "not": "doğrulama bölmesi; test kullanılmadı"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"secilen": chosen, **{e: {k: (r.get(k) or {}).get("gecti") for k in ("A", "C")}
                                            for e, r in res.items()}}, ensure_ascii=False))
    return 0


# ------------------------------------------------------------------------------------------ board bundle
def val_windows(val_npz: Path, n_classes: int = 3):
    """Raw validation windows [N, 128, 6] (86 per class, default_rng(11): the val_emul_258 selection)."""
    v = np.load(val_npz)
    y_all = v["y"]
    rng = np.random.default_rng(VAL_EMUL_SEED)
    idx = np.concatenate([rng.choice(np.where(y_all == k)[0], VAL_EMUL_PER_CLASS, replace=False)
                          for k in range(n_classes)])
    return v["x"][idx].astype(np.float32), y_all[idx].astype(np.int64), idx


def _add_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    ti.mtime = 0
    ti.mode = 0o644
    ti.uname = ti.gname = ""
    tf.addfile(ti, io.BytesIO(data))


def _npy_bytes(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, a)
    return buf.getvalue()


def build_bundle(model_dirs: Dict[str, Path], x: np.ndarray, y: np.ndarray, out_dir: Path,
                 note: str, candidate: str, informational: bool = False) -> Dict[str, Any]:
    """Deterministic tar.gz: <name>/models/<key>/..., <name>/val_windows.npy, <name>/val_labels.npy."""
    import gzip

    if candidate not in model_dirs:
        raise ValueError(f"candidate {candidate!r} is not one of the bundled models {sorted(model_dirs)}")
    files: Dict[str, bytes] = {}
    for key, d in model_dirs.items():
        for f in sorted(p for p in d.rglob("*") if p.is_file()):
            rel = f.relative_to(d).as_posix()
            if rel.endswith((".pyc",)) or "__pycache__" in rel:
                continue
            files[f"models/{key}/{rel}"] = f.read_bytes()
    files["val_windows.npy"] = _npy_bytes(x)
    files["val_labels.npy"] = _npy_bytes(y)
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = out_dir / f"{BUNDLE_NAME}.tar.gz"
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tf:
        for rel in sorted(files):
            _add_bytes(tf, f"{BUNDLE_NAME}/{rel}", files[rel])
    with open(tar_path, "wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
            gz.write(raw.getvalue())
    return {"paket": tar_path.name, "paket_sha256": sha256_file(tar_path), "paket_bayt": tar_path.stat().st_size,
            "dosyalar": {rel: hashlib.sha256(b).hexdigest() for rel, b in sorted(files.items())},
            "modeller": sorted(model_dirs), "aday": candidate, "bilgi_amacli": bool(informational),
            "pencere_sayisi": int(len(y)),
            "sinif_dagilimi": np.bincount(y, minlength=3).tolist(), "not": note}


def cmd_bundle(a) -> int:
    dirs = dict(s.split("=", 1) for s in a.model)
    x, y, _ = val_windows(a.val.expanduser())
    man = build_bundle({k: Path(v) for k, v in dirs.items()}, x, y, a.out.expanduser(),
                       "ADR-0026 kart paketi: doğrulama bölmesinden 258 ham pencere (86/sınıf, default_rng(11); "
                       "darbe sınıfı gerçek pencereye eklenmiş sentetik darbedir) + model klasörleri. Test verisi yok.",
                       a.candidate or sorted(dirs)[0], a.informational)
    a.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    a.manifest_out.write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: man[k] for k in ("paket", "paket_sha256", "paket_bayt", "modeller", "aday")}, indent=1))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("reference")
    r.add_argument("--runs", type=Path, default=ROOT / "runs")
    r.add_argument("--out", type=Path, default=BENCH / "referans_e08yfw.json")
    e = sp.add_parser("evaluate")
    e.add_argument("--runs", type=Path, required=True)
    e.add_argument("--robustness", type=Path, required=True)
    e.add_argument("--reference", type=Path, default=BENCH / "referans_e08yfw.json")
    e.add_argument("--compile", action="append", default=[], metavar="EXP=DIR")
    e.add_argument("--out", type=Path, default=BENCH / "karar_a_c.json")
    b = sp.add_parser("bundle")
    b.add_argument("--model", action="append", required=True, metavar="KEY=DIR")
    b.add_argument("--candidate", default=None, help="KEY of the rule-D candidate (default: first KEY)")
    b.add_argument("--informational", action="store_true",
                   help="no candidate passed A-C: the board check is for information only")
    b.add_argument("--val", type=Path, default=Path("~/code/tiny-aero-data/processed/uavfd_375hz_w128/val.npz"))
    b.add_argument("--out", type=Path, default=Path("~/code/tiny-aero-data/tidl_out/wide_model"))
    b.add_argument("--manifest-out", type=Path, default=BENCH / "bundle_manifest.json")
    a = ap.parse_args(argv)
    return {"reference": cmd_reference, "evaluate": cmd_evaluate, "bundle": cmd_bundle}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
