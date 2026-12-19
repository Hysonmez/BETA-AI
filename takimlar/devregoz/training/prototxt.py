"""Read and set detection thresholds in the TI meta-architecture prototxt (protobuf text format).

TI's export writes confidence_threshold 0.3, nms_threshold 0.45, top_k 200, keep_top_k 200.
The manifest is the single source: eval_conf -> confidence_threshold, nms_iou -> nms_threshold,
max_det -> top_k and keep_top_k. Usage:

    python3 training/prototxt.py --prototxt model.prototxt --manifest model/manifest.json [--yaz]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict

FIELDS = {"confidence_threshold": "eval_conf", "nms_threshold": "nms_iou", "top_k": "max_det",
          "keep_top_k": "max_det"}


def read(text: str) -> Dict[str, float]:
    out = {}
    for key in FIELDS:
        vals = re.findall(rf"(?<![a-z_]){key}\s*:\s*([-0-9.eE]+)", text)
        if not vals:
            raise ValueError(f"prototxt: {key} not found")
        if len(set(vals)) != 1:
            raise ValueError(f"prototxt: {key} has different values {vals}")
        out[key] = float(vals[0])
    return out


def expected(thresholds: dict) -> Dict[str, float]:
    return {k: float(thresholds[v]) for k, v in FIELDS.items()}


def apply(text: str, thresholds: dict) -> str:
    for key, value in expected(thresholds).items():
        literal = str(int(value)) if key in ("top_k", "keep_top_k") else repr(value)
        text = re.sub(rf"((?<![a-z_]){key}\s*:\s*)[-0-9.eE]+", rf"\g<1>{literal}", text)
    if read(text) != expected(thresholds):
        raise ValueError("prototxt thresholds did not apply")
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prototxt", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--yaz", action="store_true", help="rewrite the file; otherwise only compare")
    a = ap.parse_args(argv)
    th = json.loads(a.manifest.read_text(encoding="utf-8"))["thresholds"]
    text = a.prototxt.read_text(encoding="utf-8")
    if a.yaz:
        a.prototxt.write_text(apply(text, th), encoding="utf-8")
    got, want = read(a.prototxt.read_text(encoding="utf-8")), expected(th)
    print(json.dumps({"prototxt": got, "manifest": want}))
    return 0 if got == want else 1


if __name__ == "__main__":
    raise SystemExit(main())
