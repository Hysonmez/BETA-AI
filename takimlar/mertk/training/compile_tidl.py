#!/usr/bin/env python3
"""
SigmaFOD-TileNPU — x86_64 Ubuntu 22.04 (WSL2) TI AM67A TIDL SDK 11.0 INT8 Derleyici.

On kosul (WSL2 Ubuntu 22.04):
  source ~/tidl_ws/venv_tidl/bin/activate
  export SOC=am67a
  export TIDL_TOOLS_PATH=~/tidl_ws/edgeai-tidl-tools/tidl_tools

Ornek kullanim:
  python3 training/compile_tidl.py \
    --onnx model/yolox_fod.onnx \
    --calib-dir dataset_work/calib_images \
    --artifacts-dir model/artifacts \
    --docs-dir docs \
    --input-size 416
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import onnxruntime as ort


def letterbox_rgb_float(img_path: Path, input_size: int) -> np.ndarray:
    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"Kalibrasyon goruntusu okunamadi: {img_path}")
    h, w = img.shape[:2]
    scale = min(input_size / float(h), input_size / float(w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    px, py = (input_size - nw) // 2, (input_size - nh) // 2
    canvas[py : py + nh, px : px + nw] = resized
    rgb = canvas[:, :, ::-1].astype(np.float32)
    return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])


def main() -> None:
    parser = argparse.ArgumentParser(description="TI AM67A TIDL SDK 11.0 INT8 ONNX Derleyici")
    parser.add_argument("--onnx", type=Path, required=True, help="Giris statik batch=1 ONNX dosyasi")
    parser.add_argument("--calib-dir", type=Path, required=True, help="Kalibrasyon goruntuleri (egitim setinden, 50-100 kare)")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("model/artifacts"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    parser.add_argument("--input-size", type=int, default=416)
    parser.add_argument("--calib-frames", type=int, default=50)
    parser.add_argument("--calib-iters", type=int, default=5)
    parser.add_argument("--tensor-bits", type=int, choices=[8, 16], default=8)
    parser.add_argument("--deny-list", type=str, default="", help="Gerekirse CPU'ya birakilacak katman tipleri")
    args = parser.parse_args()

    soc = os.environ.get("SOC", "")
    if soc not in ("am67a", "j722s"):
        print(f"HATA: SOC ortam degiskeni kucuk harf 'am67a' olmali (su an: '{soc}').", file=sys.stderr)
        sys.exit(1)

    tidl_tools_path = os.environ.get("TIDL_TOOLS_PATH", "")
    if not tidl_tools_path or not Path(tidl_tools_path).exists():
        print(f"HATA: TIDL_TOOLS_PATH bulunamadi: '{tidl_tools_path}'", file=sys.stderr)
        sys.exit(1)

    calib_paths: List[Path] = sorted(
        [p for p in args.calib_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )[: args.calib_frames]
    if len(calib_paths) < 10:
        raise RuntimeError(f"En az 10 kalibrasyon goruntusu gerekli (bulunan: {len(calib_paths)})")

    if args.artifacts_dir.exists():
        shutil.rmtree(args.artifacts_dir)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    # KRITIK: T3 Gemstone O1 SDK 11.0 C7x firmware surumu = 11_00_00_00 (Forum #984)
    compile_options = {
        "tidl_tools_path": tidl_tools_path,
        "artifacts_folder": str(args.artifacts_dir),
        "tensor_bits": args.tensor_bits,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": len(calib_paths),
        "advanced_options:calibration_iterations": args.calib_iters,
        "advanced_options:c7x_firmware_version": "11_00_00_00",
        "advanced_options:add_data_convert_ops": 1,
        "debug_level": 1,
    }
    if args.deny_list:
        compile_options["deny_list"] = args.deny_list

    print(f"[TIDL] Derleme basliyor: {args.onnx} -> {args.artifacts_dir} (SOC={soc}, bits={args.tensor_bits})")
    sess_opts = ort.SessionOptions()
    sess = ort.InferenceSession(
        str(args.onnx),
        sess_options=sess_opts,
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[compile_options, {}],
    )
    input_name = sess.get_inputs()[0].name

    for idx, img_p in enumerate(calib_paths, 1):
        blob = letterbox_rgb_float(img_p, args.input_size)
        sess.run(None, {input_name: blob})
        if idx % 10 == 0 or idx == len(calib_paths):
            print(f"  Kalibrasyon: {idx}/{len(calib_paths)}")

    # NPU delegasyon grafigini docs/ altina kopyala
    args.docs_dir.mkdir(parents=True, exist_ok=True)
    for svg_name in ("runtimes_visualization.svg", "subgraph_0_tidl_net.bin.svg"):
        found = list(args.artifacts_dir.rglob(svg_name))
        if found:
            shutil.copy2(found[0], args.docs_dir / svg_name)
            print(f"[TIDL] Grafik kopyalandi -> {args.docs_dir / svg_name}")

    allowed_files = list(args.artifacts_dir.rglob("allowedNode.txt"))
    if allowed_files:
        nodes = [l.strip() for l in allowed_files[0].read_text().splitlines() if l.strip()]
        print(f"[TIDL] NPU'ya delege edilen dugum sayisi (allowedNode.txt): {len(nodes)}")

    total_mb = sum(f.stat().st_size for f in args.artifacts_dir.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"[TIDL] TAMAMLANDI! Toplam artifacts boyutu: {total_mb:.2f} MB")
    if total_mb + args.onnx.stat().st_size / (1024 * 1024) > 48.0:
        print("UYARI: model/ boyutu 50 MB sinirina yaklasti; gerekirse artifacts.tar.gz + model/indir.txt kullanin.")


if __name__ == "__main__":
    main()
