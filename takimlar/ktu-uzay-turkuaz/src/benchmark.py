#!/usr/bin/env python3
"""Speed measurements on the board.

  python3 src/benchmark.py --memory               nearest-neighbour search vs bank size
  sudo python3 src/benchmark.py --model model     network on TIDL and on CPU (TIDL needs root)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gosterogret import min_sq_dists, percentile  # noqa: E402


def timeit(fn, runs, warmup=5):
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000.0)
    return {"ort_ms": round(float(np.mean(t)), 3), "p95_ms": round(percentile(t, 95), 3)}


def bench_memory(n_query, dim, sizes, runs):
    rng = np.random.default_rng(0)
    q = rng.normal(size=(n_query, dim)).astype(np.float32)
    out = {}
    for n in sizes:
        b = rng.normal(size=(n, dim)).astype(np.float32)
        sq = (b * b).sum(1)
        out[n] = timeit(lambda: min_sq_dists(q, b, sq), runs)
        print(f"memory search  query={n_query}x{dim}  bank={n:5d}  {out[n]}", flush=True)
    return out


def bench_network(model_dir, runs, modes):
    import cv2
    from gosterogret.features import FeatureExtractor

    img = (np.random.default_rng(0).integers(0, 255, (480, 640, 3))).astype(np.uint8)
    out = {}
    for mode in modes:
        try:
            fx = FeatureExtractor(model_dir, mode=mode)
        except Exception as e:  # noqa: BLE001
            print(f"network {mode}: unavailable ({e})")
            continue
        x = fx.preprocess(img)
        out[mode] = {
            "preprocess": timeit(lambda: fx.preprocess(img), runs),
            "network": timeit(lambda: fx.run(x), runs),
            "extract_total": timeit(lambda: fx.extract(img), runs),
        }
        acc = fx.accelerator_ms()
        if acc is not None:
            out[mode]["accelerator_last_ms"] = round(acc, 3)
        print(f"network {mode}: {json.dumps(out[mode])}", flush=True)
        del fx
    _ = cv2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", action="store_true")
    ap.add_argument("--model", help="model directory (benchmarks the network)")
    ap.add_argument("--modes", default="tidl,cpu")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--query", type=int, default=1024)
    ap.add_argument("--sizes", default="1024,2048,4096,8192")
    ap.add_argument("--json", help="write results here")
    a = ap.parse_args()
    if not a.memory and not a.model:
        ap.error("give --memory and/or --model")
    res = {}
    if a.memory:
        res["memory"] = bench_memory(a.query, a.dim, [int(s) for s in a.sizes.split(",")], max(10, a.runs // 5))
    if a.model:
        res["network"] = bench_network(a.model, a.runs, a.modes.split(","))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
