"""Still-image detection without a camera: image file or folder -> annotated JPEG + JSON per image.

    sudo su; source /opt/t3-edgeai-env; cd takimlar/devregoz
    PYTHONPATH=src python3 -m devregoz.annotate --goruntu ~/gorseller --cikti ~/tespit [--mod tidl|cpu]

Same Detector, thresholds (manifest live_conf unless --esik) and overlay as the live demo.
Writes <name>_tespit.jpg and <name>.json ({"goruntu","genislik","yukseklik","esik","saglayici",
"ms","sayim","tespitler":[[x1,y1,x2,y2,skor,sinif],...]} in original pixels).
Exit codes: 0 ok, 2 usage/config, 3 model/runtime, 4 no readable image.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import log, manifest, metrics, postprocess

TEAM_ROOT = Path(__file__).resolve().parents[2]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="devregoz.annotate")
    ap.add_argument("--goruntu", type=Path, required=True, help="image file or folder (.jpg/.jpeg/.png)")
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=TEAM_ROOT / "model" / "manifest.json")
    ap.add_argument("--mod", choices=("tidl", "cpu"), default="tidl")
    ap.add_argument("--esik", type=float, default=None, help="confidence threshold, default manifest live_conf")
    ap.add_argument("--log-seviye", choices=sorted(log.LEVELS), default="INFO")
    a = ap.parse_args(argv)
    log.setup(a.log_seviye)
    import cv2

    from .camera import list_images
    from .demo import draw
    from .detector import Detector
    from .postprocess import OutputError
    from .runtime import InferenceError

    try:
        m = manifest.load(a.manifest)
    except manifest.ManifestError as e:
        log.error("annotate", "config_invalid", reason=e)
        return 2
    conf = m.live_conf if a.esik is None else a.esik
    if not 0.0 <= conf <= 1.0:
        log.error("annotate", "config_invalid", reason="--esik must be within 0..1")
        return 2
    files = list_images(a.goruntu)
    if not files:
        log.error("annotate", "no_images", path=a.goruntu)
        return 4
    a.cikti.mkdir(parents=True, exist_ok=True)
    try:
        det = Detector(m, a.mod)
    except InferenceError as e:
        log.error("annotate", "runtime_failed", reason=e)
        return 3
    done = 0
    try:
        for p in files:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                log.warn("annotate", "image_unreadable", path=p.name)
                continue
            r = det(img, conf)
            r.dets = postprocess.one_label_per_part(r.dets, m.nms_iou)
            counts = metrics.counts(r.dets, m.num_classes, conf)
            rows = [{"sinif": c, "bulunan": int(n), "beklenen": None, "durum": "sayim"}
                    for c, n in zip(m.classes, counts, strict=True)]
            provider = "TIDL" if det.runtime.tidl_active else "CPU"
            vis = draw(img.copy(), r.dets, m.classes, rows, f"{provider} {r.ms['total']:.1f} ms {p.name}")
            cv2.imwrite(str(a.cikti / f"{p.stem}_tespit.jpg"), vis)
            out = {"goruntu": p.name, "genislik": img.shape[1], "yukseklik": img.shape[0], "esik": conf,
                   "saglayici": provider, "ms": r.ms, "sayim": dict(zip(m.classes, map(int, counts), strict=True)),
                   "tespitler": r.dets.tolist()}
            (a.cikti / f"{p.stem}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
            log.info("annotate", "image_done", path=p.name, boxes=int((r.dets[:, 4] >= conf).sum()) if len(r.dets)
                     else 0, total_ms=round(r.ms["total"], 2))
            done += 1
    except (InferenceError, OutputError) as e:
        log.error("annotate", "inference_error", reason=e)
        return 3
    finally:
        det.close()
        log.close()
    return 0 if done else 4


if __name__ == "__main__":
    sys.exit(main())
