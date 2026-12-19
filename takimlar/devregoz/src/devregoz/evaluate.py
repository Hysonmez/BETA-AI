"""Official evaluation entry: test set -> sonuc.json plus diagnostics in the same folder.

    python3 -m devregoz.evaluate --test-seti T --manifest M --sonuc S [--mod tidl|cpu]

Exit codes: 0 ok, 2 usage, 3 model/runtime/environment, 4 data, 5 report.
Writes next to sonuc.json: tahminler.jsonl (full precision), zamanlama.csv, ortam.json, log.txt.
No camera, network or GUI. A TIDL run never silently falls back to CPU.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from . import __version__, dataset, log, manifest, metrics, postprocess, report

WARMUP_RUNS = 20


def _subset_map(samples, preds, gts, nc: int, name: str) -> Optional[float]:
    idx = dataset.subset_indices(samples, name)
    if not idx:
        return None
    return metrics.mean_ap(metrics.per_class_ap([preds[i] for i in idx], [gts[i] for i in idx], nc))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="devregoz.evaluate")
    ap.add_argument("--test-seti", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--sonuc", required=True, type=Path)
    ap.add_argument("--mod", choices=("tidl", "cpu"), default="tidl")
    ap.add_argument("--log-seviye", choices=sorted(log.LEVELS), default="INFO")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    out_dir = a.sonuc.parent
    log.setup(a.log_seviye, out_dir / "log.txt")
    log.info("evaluate", "start", version=__version__, python=platform.python_version(), mode=a.mod)
    from .postprocess import OutputError
    from .runtime import InferenceError, environment

    det = None
    stage = "manifest"
    try:
        m = manifest.load(a.manifest)
        stage = "model_files"
        checked = manifest.verify_files(m, require_artifacts=(a.mod == "tidl"))
        log.info("evaluate", "model_verified", model=m.model_id, files=len(checked), state=m.state)
        stage = "session"
        from .detector import Detector

        det = Detector(m, a.mod)
    except (manifest.ManifestError, InferenceError) as e:
        log.error("evaluate", "model_error", stage=stage, reason=e)
        return 3
    try:
        stage = "dataset"
        samples = dataset.load(a.test_seti, m.num_classes, expected_count=m.test_count)
        import cv2
    except (dataset.DatasetError, OSError) as e:
        log.error("evaluate", "data_error", stage=stage, reason=e)
        det.close()
        return 4
    counts = {k: len(dataset.subset_indices(samples, k)) for k in (*dataset.BOARDS, "negatif")}
    log.info("evaluate", "dataset", samples=len(samples), **counts)

    preds, gts, totals = [], [], []
    current = "warmup"
    try:
        first = cv2.imread(str(samples[0].image), cv2.IMREAD_COLOR)
        for _ in range(WARMUP_RUNS):
            det(first, m.eval_conf)
        with open(out_dir / "tahminler.jsonl", "w", encoding="utf-8") as fp, \
                open(out_dir / "zamanlama.csv", "w", encoding="utf-8") as ft:
            ft.write("index,image,pre_ms,infer_ms,post_ms,total_ms,dropped_zero_area\n")
            for i, s in enumerate(samples):
                current = s.image.name
                img = cv2.imread(str(s.image), cv2.IMREAD_COLOR)
                if img is None:
                    raise dataset.DatasetError(f"unreadable during run: {s.image}")
                r = det(img, m.eval_conf)
                preds.append(r.dets)
                gts.append(s.gt)
                totals.append(r.ms["total"])
                fp.write(json.dumps({"index": i, "image": s.image.name, "subset": s.subset,
                                     "dets": r.dets.tolist()}) + "\n")
                ft.write(f"{i},{s.image.name},{r.ms['pre']:.4f},{r.ms['infer']:.4f},{r.ms['post']:.4f},"
                         f"{r.ms['total']:.4f},{r.dropped_zero_area}\n")
    except (InferenceError, OutputError) as e:
        log.error("evaluate", "inference_error", sample=current, reason=e)
        return 3
    except dataset.DatasetError as e:
        log.error("evaluate", "data_error", sample=current, reason=e)
        return 4
    finally:
        tidl_active = det.runtime.tidl_active
        providers = list(det.runtime.active)
        det.close()

    nc = m.num_classes
    aps = metrics.per_class_ap(preds, gts, nc)
    map_all = metrics.mean_ap(aps)
    sup = metrics.support(gts, nc)
    extra = {f"ap50_{m.classes[c]}": v for c, v in aps.items()}
    extra.update({f"destek_{m.classes[c]}": float(n) for c, n in enumerate(sup)})
    extra.update({f"map50_kart_{b}": _subset_map(samples, preds, gts, nc, b) for b in dataset.BOARDS})
    extra.update({"map50_sinif_sayisi": float(sum(v is not None for v in aps.values())),
                  "tidl_aktif": 1.0 if tidl_active else 0.0,
                  "canli_esik": m.live_conf})
    shown = [postprocess.one_label_per_part(p[p[:, 4] >= m.live_conf], m.nms_iou) for p in preds]  # as on the page
    extra.update(metrics.prf(shown, gts, nc, m.live_conf))
    extra.update(metrics.count_metrics(shown, gts, nc, m.live_conf))
    mean_ms = float(np.mean(totals))
    optional = {"fps": 1000.0 / mean_ms if mean_ms > 0 else None, "gecikme_ort_ms": mean_ms,
                "gecikme_p95_ms": metrics.percentile(totals, 95), "ornek_sayisi": len(samples)}
    try:
        data = report.build("mAP@0.5", map_all, optional, extra)
        env = {"version": __version__, "model_id": m.model_id, "providers": providers,
               "python": platform.python_version(), "machine": platform.machine(),
               "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "subsets": counts}
        try:
            env.update(environment())
        except InferenceError:
            pass
        report.write_atomic(out_dir / "ortam.json", env)
        report.write_atomic(a.sonuc, data)
    except (report.ReportError, OSError, ValueError) as e:
        log.error("evaluate", "report_error", reason=e)
        return 5
    log.info("evaluate", "done", map50=round(map_all, 6), fps=round(optional["fps"] or 0.0, 2),
             tidl=tidl_active)
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
