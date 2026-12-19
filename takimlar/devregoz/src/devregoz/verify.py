"""Install-time model check used by kurulum.sh (no onnxruntime needed).

    python3 -m devregoz.verify --manifest model/manifest.json [--onnx-load]

Exit 0 when the manifest is valid and every model file exists with the declared SHA256;
1 otherwise. --onnx-load additionally parses the ONNX graph when the onnx package is present.
"""
from __future__ import annotations

import argparse
import sys

from . import manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="devregoz.verify")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--onnx-load", action="store_true")
    a = ap.parse_args(argv)
    try:
        m = manifest.load(a.manifest)
        files = manifest.verify_files(m)
    except manifest.ManifestError as e:
        print(f"[verify] HATA: {e}", file=sys.stderr)
        return 1
    if a.onnx_load:
        try:
            import onnx
        except ImportError:
            print("[verify] onnx paketi yok, graf yükleme atlandı", file=sys.stderr)
        else:
            onnx.checker.check_model(onnx.load(str(m.onnx)))
    print(f"[verify] OK model={m.model_id} durum={m.state} dosya={len(files)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
