"""Offload proof: open an ONNX (+ artifacts) with a chosen provider and record everything.

    sudo su; source /opt/t3-edgeai-env
    python3 scripts/probe_model.py --onnx M.onnx --artifacts A/ --provider tidl --input-npy x.npy \
        --output-dir ~/devregoz-smoke/run1 [--image frame.jpg --size 640]

Writes probe.json: ORT version, providers, IO names/types/shapes, net header, per-run wall time,
TI counters (subgraph proc/copy ms) for WARMUP+RUNS runs, output summaries for the npy input
(and the image, if given). Exit 0 only if every run succeeded and, for --provider tidl, TIDL is
the active first provider AND TI counters report at least one subgraph with proc time > 0.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from devregoz.runtime import ti_stats  # noqa: E402

WARMUP, RUNS = 20, 10


def summary(outs, names):
    return {n: {"dtype": str(o.dtype), "shape": list(o.shape),
                "head": np.asarray(o).reshape(-1)[:12].tolist()} for n, o in zip(names, outs, strict=False)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--artifacts", type=Path)
    ap.add_argument("--provider", choices=("tidl", "cpu"), required=True)
    ap.add_argument("--input-npy", type=Path, required=True)
    ap.add_argument("--image", type=Path)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    import onnxruntime as ort

    a.output_dir.mkdir(parents=True, exist_ok=False)
    providers = ["CPUExecutionProvider"]
    header = None
    if a.provider == "tidl":
        nets = sorted(a.artifacts.glob("*_tidl_net.bin")) if a.artifacts else []
        if not nets:
            raise SystemExit("HATA: --artifacts içinde *_tidl_net.bin yok")
        header = f"0x{int.from_bytes(nets[0].read_bytes()[:4], 'little'):08x}"
        providers = [("TIDLExecutionProvider", {"artifacts_folder": str(a.artifacts), "core_number": 1,
                                                 "debug_level": 0}), "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(a.onnx), providers=providers)
    inp = sess.get_inputs()[0]
    names = [o.name for o in sess.get_outputs()]
    x = np.load(a.input_npy)
    wall, stats, ok = [], [], True
    for i in range(WARMUP + RUNS):
        t0 = time.perf_counter_ns()
        outs = sess.run(names, {inp.name: x})
        dt = (time.perf_counter_ns() - t0) / 1e6
        if i >= WARMUP:
            wall.append(dt)
            stats.append(ti_stats(sess) if a.provider == "tidl" else None)
    result = {"ort_version": ort.__version__, "available": ort.get_available_providers(),
              "active": sess.get_providers(), "net_header": header,
              "input": {"name": inp.name, "type": inp.type, "shape": inp.shape},
              "outputs": [{"name": o.name, "type": o.type, "shape": o.shape} for o in sess.get_outputs()],
              "npy_sha_shape": [list(x.shape), str(x.dtype)], "npy_outputs": summary(outs, names),
              "wall_ms": wall, "ti": stats}
    if a.image:
        import cv2

        from devregoz import preprocess
        img = cv2.imread(str(a.image), cv2.IMREAD_COLOR)
        xi, _ = preprocess.prepare(img, a.size, "BGR", [0, 0, 0], [1, 1, 1],
                                   "float32" if "float" in inp.type else "uint8")
        result["image_outputs"] = summary(sess.run(names, {inp.name: xi}), names)
    if a.provider == "tidl":
        ok = sess.get_providers()[0] == "TIDLExecutionProvider" and all(
            s and s.get("subgraphs", 0) >= 1 and s.get("proc_ms", 0) > 0 for s in stats)
    result["pass"] = ok
    (a.output_dir / "probe.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("active", "net_header", "input", "pass")}, indent=2, default=str))
    del sess
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
