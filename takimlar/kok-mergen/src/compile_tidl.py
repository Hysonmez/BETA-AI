#!/usr/bin/env python3
"""T3 Gemstone O1 (TI AM67A) NPU (TIDL) Model Derleme Betiği.

Bu betik T3 Gemstone O1 kartında (veya TI Edge AI SDK 11.0 kurulu ortamda)
`model/decoy_classifier.onnx` dosyasını AM67A C7x/MMA NPU hızlandırıcısı için
derler ve artefaktları `model/decoy_classifier_tidl_artifacts/` klasörüne yazar.

`src/inference.py` bu klasörü otomatik algılar ve `TIDLExecutionProvider`
ile donanım hızlandırmalı çıkarıma geçer.

Kullanım (T3 Gemstone O1 kartında):
    sudo python3 takimlar/kok-mergen/src/compile_tidl.py
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from inference import IMAGENET_MEAN, IMAGENET_STD

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_calibration_tensors(calib_dir: Path, max_samples: int = 24, img_size: int = 224) -> list[np.ndarray]:
    images = sorted(p for p in calib_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    tensors: list[np.ndarray] = []
    for path in images[:max_samples]:
        img = cv2.imread(str(path))
        if img is None:
            continue
        resized = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        chw = np.transpose(norm, (2, 0, 1))
        tensors.append(np.expand_dims(chw, axis=0).astype(np.float32))
    if not tensors:
        # Kalibrasyon görseli yoksa rastgele tensörlerle yedek kalibrasyon
        rng = np.random.default_rng(42)
        tensors = [rng.standard_normal((1, 3, img_size, img_size)).astype(np.float32) for _ in range(8)]
    return tensors


def main() -> int:
    team_dir = Path(__file__).resolve().parent.parent
    onnx_path = team_dir / "model" / "decoy_classifier.onnx"
    artifacts_dir = team_dir / "model" / "decoy_classifier_tidl_artifacts"
    calib_dir = team_dir / "test-seti" / "goruntuler"

    if not onnx_path.is_file():
        print(f"HATA: Model bulunamadı: {onnx_path}", file=sys.stderr)
        return 1

    available = ort.get_available_providers()
    if "TIDLCompilationProvider" not in available:
        print(
            f"HATA: TIDLCompilationProvider bu ortamda yok (mevcut: {available}).\n"
            "Bu betiği T3 Gemstone O1 kartında (t3-gem-o1-edgeai 11.0, sudo ile) çalıştırın.",
            file=sys.stderr,
        )
        return 2

    if artifacts_dir.exists():
        shutil.rmtree(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    calib_tensors = load_calibration_tensors(calib_dir)
    compile_options = {
        "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
        "artifacts_folder": str(artifacts_dir),
        "platform": os.environ.get("SOC", "AM67A"),
        "tensor_bits": 8,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": len(calib_tensors),
        "advanced_options:calibration_iterations": 10,
        "debug_level": 1,
    }

    print(f"[TIDL] Derleniyor: {onnx_path} -> {artifacts_dir} ({len(calib_tensors)} kalibrasyon karesi)")
    so = ort.SessionOptions()
    sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=so,
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[compile_options, {}],
    )
    input_name = sess.get_inputs()[0].name
    for idx, tensor in enumerate(calib_tensors, 1):
        sess.run(None, {input_name: tensor})
        if idx % 8 == 0 or idx == len(calib_tensors):
            print(f"[TIDL] Kalibrasyon: {idx}/{len(calib_tensors)}")

    print(f"[TIDL] Derleme tamamlandı! Artefaktlar hazır: {artifacts_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
