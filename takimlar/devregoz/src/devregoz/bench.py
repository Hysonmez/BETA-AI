"""Benchmarks B01 (TIDL stage times) and B04 (CPU vs TIDL), one provider per process.

    python3 scripts/bench_liste.py --goruntu test-seti/goruntuler --n 20 --cikti liste.txt
    python3 -m devregoz.bench run --mod tidl --liste liste.txt --cikti /tmp/b01
    python3 -m devregoz.bench run --mod cpu  --liste liste.txt --cikti /tmp/b04cpu
    python3 -m devregoz.bench compare /tmp/b04cpu/summary.json /tmp/b01/summary.json

Both sides use the same fixed image list, WARMUP_RUNS warm-up runs and the same repeat count.
Raw per-run times go to raw.csv; speed-up uses paired p50 of the ORT call (infer).
Decode time of JPEG files is excluded (images are decoded once before timing).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import log, manifest, metrics

TEAM_ROOT = Path(__file__).resolve().parents[2]
WARMUP_RUNS = 20
STAGES = ("pre", "infer", "post", "total")


def read_list(path: Path, base: Path) -> List[Path]:
    paths = [base / line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = [str(p) for p in paths if not p.is_file()]
    if not paths or missing:
        raise FileNotFoundError(f"bench list empty or missing files: {missing[:3]}")
    return paths


def cmd_run(a) -> int:
    import cv2

    from .detector import Detector

    log.setup("INFO", a.cikti / "log.txt")
    m = manifest.load(a.manifest)
    files = read_list(a.liste, TEAM_ROOT)
    images = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in files]
    det = Detector(m, a.mod)
    try:
        for _ in range(WARMUP_RUNS):
            det(images[0], m.eval_conf)
        times = {k: [] for k in STAGES}
        ti: List[dict] = []
        with open(a.cikti / "raw.csv", "w", encoding="utf-8") as f:
            f.write("repeat,index,image," + ",".join(f"{k}_ms" for k in STAGES) + ",ti_proc_ms\n")
            for rep in range(a.tekrar):
                for i, (p, im) in enumerate(zip(files, images, strict=False)):
                    r = det(im, m.eval_conf)
                    for k in STAGES:
                        times[k].append(r.ms[k])
                    proc = r.ti.get("proc_ms") if r.ti else None
                    if r.ti:
                        ti.append(r.ti)
                    f.write(f"{rep},{i},{p.name}," + ",".join(f"{r.ms[k]:.4f}" for k in STAGES)
                            + f",{'' if proc is None else f'{proc:.4f}'}\n")
        summary = {"mode": a.mod, "tidl_active": det.runtime.tidl_active, "images": len(files),
                   "repeats": a.tekrar, "warmup": WARMUP_RUNS,
                   "stages": {k: {"p50": metrics.percentile(v, 50), "p95": metrics.percentile(v, 95),
                                  "p99": metrics.percentile(v, 99), "n": len(v)} for k, v in times.items()},
                   "ti_proc_ms_p50": metrics.percentile([t["proc_ms"] for t in ti if "proc_ms" in t], 50)}
    finally:
        det.close()
    (a.cikti / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("bench", "done", mode=a.mod, out=a.cikti / "summary.json")
    return 0


def cmd_compare(a) -> int:
    cpu = json.loads(Path(a.cpu).read_text(encoding="utf-8"))
    tidl = json.loads(Path(a.tidl).read_text(encoding="utf-8"))
    if cpu["mode"] != "cpu" or tidl["mode"] != "tidl" or not tidl["tidl_active"]:
        raise SystemExit("compare needs a cpu summary and an active tidl summary")
    if (cpu["images"], cpu["repeats"]) != (tidl["images"], tidl["repeats"]):
        raise SystemExit("summaries use different image counts or repeats")
    speedup: Optional[float] = cpu["stages"]["infer"]["p50"] / tidl["stages"]["infer"]["p50"]
    print(json.dumps({"hizlanma_infer_p50": speedup,
                      "cpu_infer_p50_ms": cpu["stages"]["infer"]["p50"],
                      "tidl_infer_p50_ms": tidl["stages"]["infer"]["p50"]}, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="devregoz.bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--mod", choices=("tidl", "cpu"), required=True)
    r.add_argument("--liste", type=Path, required=True)
    r.add_argument("--manifest", type=Path, default=TEAM_ROOT / "model" / "manifest.json")
    r.add_argument("--cikti", type=Path, required=True)
    r.add_argument("--tekrar", type=int, default=3)
    c = sub.add_parser("compare")
    c.add_argument("cpu")
    c.add_argument("tidl")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        a.cikti.mkdir(parents=True, exist_ok=False)
        return cmd_run(a)
    return cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
