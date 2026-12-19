#!/usr/bin/env python3
"""Tek float32 girişli bir modeli çalıştır ve tüm çıktıları kaydet."""
import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--girdi", type=Path, required=True)
    parser.add_argument("--cikti", type=Path, required=True, help="İlk çıktı için .npy yolu")
    parser.add_argument("--provider", choices=["TIDLExecutionProvider", "CPUExecutionProvider"],
                        default="TIDLExecutionProvider")
    parser.add_argument("--tekrar", type=int, default=10)
    args = parser.parse_args()
    if args.tekrar < 1 or args.cikti.suffix != ".npy":
        parser.error("Tekrar sayısı pozitif ve çıktı uzantısı .npy olmalı.")
    if args.provider not in ort.get_available_providers():
        parser.error(f"Sağlayıcı bulunamadı: {args.provider}")
    providers = ["CPUExecutionProvider"]
    if args.provider == "TIDLExecutionProvider":
        if not args.artifacts or not (args.artifacts / "allowedNode.txt").is_file():
            parser.error("--artifacts ile geçerli bir derleme dizini verin.")
        options = {"artifacts_folder": str(args.artifacts.resolve()),
                   "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
                   "debug_level": "0"}
        providers.insert(0, (args.provider, options))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(args.model), sess_options=so, providers=providers)
    session.disable_fallback()
    if session.get_providers()[0] != args.provider:
        parser.error("İstenen sağlayıcı etkinleştirilemedi.")
    inp, = session.get_inputs()
    feed = {inp.name: np.load(args.girdi, allow_pickle=False)}
    session.run(None, feed)  # Isınma süresi ölçüme dahil değil.
    start = perf_counter()
    for _ in range(args.tekrar):
        outputs = session.run(None, feed)
    ms = (perf_counter() - start) * 1000 / args.tekrar
    print(f"{args.provider} | {args.tekrar} tekrar | ortalama gecikme {ms:.3f} ms")
    args.cikti.parent.mkdir(parents=True, exist_ok=True)
    for i, output in enumerate(outputs):
        path = args.cikti if not i else args.cikti.with_stem(f"{args.cikti.stem}_{i}")
        np.save(path, output)
        print(f"Çıktı {i}: {path} {output.shape}")


if __name__ == "__main__":
    main()
