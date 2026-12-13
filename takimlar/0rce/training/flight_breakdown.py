"""ADR-0022 (C): per-flight and per-base-window breakdown of existing official test predictions (no inference).

python -m training.flight_breakdown      # -> benchmarks/dogrulama_2026-12-14/ucus_dokumu_test.json

Reads only prediction files written by official runs (tahminler.csv), the labels file test-seti/etiketler.csv
(grup = flight) and test-seti/kaynak_bilgisi.json (flight, IMU, t0 = base window identity). No model is loaded
and no sensor window is read. Before any breakdown the official macro F1 is recomputed from the prediction file
and must equal the committed metrik_degeri to 6 decimals.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tiny_aero.metrics import classification_report  # noqa: E402
from training.rigour_common import _clean, git_commit, prop  # noqa: E402

OUT_DIR = ROOT / "benchmarks" / "dogrulama_2026-12-14"
TEST_DIR = ROOT / "test-seti"
IMPACT = "impact_or_shock"

# name -> (prediction file, committed reference json, key path to the official result dict)
RUNS: Dict[str, Dict[str, object]] = {
    "final_test_arm64_cpu_2026-12-10": {
        "predictions": "benchmarks/dogrulama_2026-12-14/tahminler_final_test_arm64_cpu.csv",
        "reference": "benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json", "key": []},
    "o1_tidl_2026-12-11": {
        "predictions": "benchmarks/dogrulama_2026-12-14/tahminler_o1_tidl.csv",
        "reference": "benchmarks/o1_2026-12-11/resmi_calistir/0rce/durum.json", "key": ["sonuc"]},
}


def read_csv(p: Path) -> List[Dict[str, str]]:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_labels(test_dir: Path = TEST_DIR):
    classes = [c.strip() for c in (test_dir / "siniflar.txt").read_text(encoding="utf-8").splitlines() if c.strip()]
    lab = {r["dosya_adi"]: r for r in read_csv(test_dir / "etiketler.csv")}
    src = {r["dosya_adi"]: r for r in json.loads((test_dir / "kaynak_bilgisi.json").read_text(encoding="utf-8"))}
    return classes, lab, src


def base_key(src: Dict[str, object]) -> str:
    """Base window identity: flight, IMU and window start time (impact samples keep the base window's t0)."""
    return f"{src['flight']}|imu{src['imu']}|{float(src['t0']):.6f}"


def official_check(rows: Sequence[Dict[str, str]], classes: List[str], lab: Dict[str, Dict[str, str]],
                   reference: Dict[str, object]) -> Dict[str, object]:
    for r in rows:
        if r["gercek"] != lab[r["dosya_adi"]]["sinif"]:
            raise RuntimeError(f"{r['dosya_adi']}: label in predictions differs from etiketler.csv")
    y = [classes.index(r["gercek"]) for r in rows]
    p = [classes.index(r["tahmin"]) for r in rows]
    rep = classification_report(y, p, classes)
    real = [i for i, v in enumerate(y) if classes[v] != IMPACT]
    rr = classification_report([y[i] for i in real], [p[i] for i in real], classes)
    got = round(float(rep["macro_f1"]), 6)
    got_real = round(float(rr["macro_f1"]), 6)
    ref = float(reference["metrik_degeri"])
    ref_real = float(reference["ek_metrikler"]["gercek_veri_macro_f1"])  # type: ignore[index]
    ok = got == ref and got_real == ref_real and len(rows) == int(reference["ornek_sayisi"])
    return {"macro_f1_from_file": got, "macro_f1_committed": ref, "real_macro_f1_from_file": got_real,
            "real_macro_f1_committed": ref_real, "n": len(rows), "reproduces_exactly": ok,
            "confusion_matrix": rep["confusion_matrix"]}


def breakdown(rows: Sequence[Dict[str, str]], classes: List[str], lab: Dict[str, Dict[str, str]],
              src: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    per_flight: Dict[str, Dict[str, object]] = {}
    by_flight = defaultdict(list)
    for r in rows:
        g = lab[r["dosya_adi"]]["grup"]
        if str(src[r["dosya_adi"]]["flight"]).lower().replace("_", "-") != g:
            raise RuntimeError(f"{r['dosya_adi']}: grup and kaynak_bilgisi flight disagree")
        by_flight[g].append(r)
    for g in sorted(by_flight):
        rs = by_flight[g]
        real = [r for r in rs if r["gercek"] != IMPACT]
        imp = [r for r in rs if r["gercek"] == IMPACT]
        per_flight[g] = {
            "all": prop(sum(r["tahmin"] == r["gercek"] for r in rs), len(rs)),
            "real": prop(sum(r["tahmin"] == r["gercek"] for r in real), len(real)),
            "impact": prop(sum(r["tahmin"] == r["gercek"] for r in imp), len(imp)),
            "real_true_class": sorted({r["gercek"] for r in real}),
            "real_predictions": dict(Counter(r["tahmin"] for r in real)),
            "impact_predictions": dict(Counter(r["tahmin"] for r in imp))}

    # impact base windows
    real_by_base = {base_key(src[r["dosya_adi"]]): r for r in rows if r["gercek"] != IMPACT}
    imp_rows = [r for r in rows if r["gercek"] == IMPACT]
    imp_by_base = defaultdict(list)
    for r in imp_rows:
        imp_by_base[base_key(src[r["dosya_adi"]])].append(r)
    mult = Counter(len(v) for v in imp_by_base.values())
    shared = [r for r in imp_rows if base_key(src[r["dosya_adi"]]) in real_by_base]
    not_shared = [r for r in imp_rows if base_key(src[r["dosya_adi"]]) not in real_by_base]
    shared_real_ok = [real_by_base[base_key(src[r["dosya_adi"]])]["tahmin"] ==
                      real_by_base[base_key(src[r["dosya_adi"]])]["gercek"] for r in shared]
    per_base_flight = Counter(str(src[r["dosya_adi"]]["flight"]) for r in imp_rows)
    by_base_label = defaultdict(list)
    for r in imp_rows:
        by_base_label[str(src[r["dosya_adi"]].get("base_label"))].append(r)
    all_bases = set(real_by_base) | set(imp_by_base)
    impact = {
        "n_impact_samples": len(imp_rows),
        "n_distinct_impact_base_windows": len(imp_by_base),
        "impact_samples_per_base_window": {str(k): v for k, v in sorted(mult.items())},
        "impact_samples_whose_base_is_also_a_real_sample": len(shared),
        "impact_accuracy_base_also_real": prop(sum(r["tahmin"] == IMPACT for r in shared), len(shared)),
        "impact_accuracy_base_not_in_set": prop(sum(r["tahmin"] == IMPACT for r in not_shared), len(not_shared)),
        "real_twin_correct_for_shared_bases": prop(sum(shared_real_ok), len(shared_real_ok)),
        "impact_samples_per_flight": dict(sorted(per_base_flight.items())),
        "impact_accuracy_by_base_label": {k: prop(sum(r["tahmin"] == IMPACT for r in v), len(v))
                                          for k, v in sorted(by_base_label.items())},
        "n_distinct_base_windows_all_samples": len(all_bases)}
    errors = sorted(((lab[r["dosya_adi"]]["grup"], r["gercek"], r["tahmin"]) for r in rows
                     if r["tahmin"] != r["gercek"]))
    return {"per_flight": per_flight, "impact_base_windows": impact,
            "errors_by_flight_true_pred": {f"{g}:{t}->{p}": n for (g, t, p), n in sorted(Counter(errors).items())}}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(names: Optional[Sequence[str]] = None, test_dir: Path = TEST_DIR) -> Dict[str, object]:
    classes, lab, src = load_labels(test_dir)
    out: Dict[str, object] = {
        "protocol": "docs/adr/0022-lomo-classical-baseline.md (C)", "git_commit": git_commit(),
        "inference_run": False,
        "inputs_note": "prediction files of official runs + test-seti/etiketler.csv and kaynak_bilgisi.json; "
                       "no model loaded, no sensor window read",
        "labels_sha256": {"etiketler.csv": _sha(test_dir / "etiketler.csv"),
                          "kaynak_bilgisi.json": _sha(test_dir / "kaynak_bilgisi.json")},
        "runs": {}}
    preds = {}
    for name in names or list(RUNS):
        cfg = RUNS[name]
        pfile = ROOT / str(cfg["predictions"])
        ref = json.loads((ROOT / str(cfg["reference"])).read_text(encoding="utf-8"))
        for k in cfg["key"]:  # type: ignore[union-attr]
            ref = ref[k]
        rows = read_csv(pfile)
        chk = official_check(rows, classes, lab, ref)
        entry: Dict[str, object] = {"predictions": cfg["predictions"], "predictions_sha256": _sha(pfile),
                                    "reference": cfg["reference"], "official_check": chk}
        if not chk["reproduces_exactly"]:
            entry["breakdown"] = None
            entry["note"] = "official macro F1 not reproduced from the file; breakdown not written (ADR-0022 C)"
        else:
            entry["breakdown"] = breakdown(rows, classes, lab, src)
        out["runs"][name] = entry  # type: ignore[index]
        preds[name] = {r["dosya_adi"]: r["tahmin"] for r in rows}
    if len(preds) == 2:
        (a, pa), (b, pb) = preds.items()
        diff = sorted(k for k in pa if pa[k] != pb.get(k))
        out["prediction_differences"] = {
            "pair": [a, b], "n_different": len(diff),
            "by_flight_true": dict(Counter(f"{lab[k]['grup']}:{lab[k]['sinif']}" for k in diff)),
            "transitions": dict(Counter(f"{pa[k]}->{pb[k]}" for k in diff))}
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DIR / "ucus_dokumu_test.json")
    a = ap.parse_args(argv)
    res = run()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(_clean(res), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for n, e in res["runs"].items():
        print(n, e["official_check"]["macro_f1_from_file"], e["official_check"]["reproduces_exactly"])
    print("wrote", a.out)
    return 0 if all(e["official_check"]["reproduces_exactly"] for e in res["runs"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
