#!/usr/bin/env python3
"""Compiles the student ONNX for the AM67A C7x/MMA with TIDL (x86 PC, edgeai-tidl-tools 11_00_06_00).

Run inside the edgeai-tidl-tools environment (TIDL_TOOLS_PATH set, TI onnxruntime installed):

    python3 training/compile_tidl.py --onnx build/teacher_rand.onnx --splits data/splits.json --version wrn50-rand128

Writes the team's model/ folder: feature_net.onnx, model.json, artifacts/. Calibration images come
from the TRAINING list only (never from test-seti/ products).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

from data import TEAM_DIR, imread, list_images, load_splits, preprocess
from gosterogret import Config

EXPECTED_MAGIC = "29042520"   # first 4 bytes of subgraph_0_tidl_net.bin that the board accepted
                              # (a competitor's note, 8 Dec 2026; see plan section 2.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, type=Path)
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--calib-dir", action="append", default=[], help="extra calibration image folder")
    ap.add_argument("--n-calib", type=int, default=50)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--accuracy-level", type=int, default=1)
    ap.add_argument("--tensor-bits", type=int, default=8)
    ap.add_argument("--output-16bit", action="store_true", help="fallback Y2: 16-bit output layer")
    ap.add_argument("--out", default=str(TEAM_DIR / "model"), type=Path)
    ap.add_argument("--version", required=True, help="string recorded in model.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-compile", action="store_true",
                    help="only run the checks and write model.json from an existing model/artifacts")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    tools = os.environ.get("TIDL_TOOLS_PATH")
    if not tools:
        raise SystemExit("TIDL_TOOLS_PATH is not set: source ~/gosterogret/tidl_env.sh")
    pool = load_splits(a.splits)["train"] if a.splits and Path(a.splits).exists() else []
    for d in a.calib_dir:
        pool += list_images(Path(d))
    if len(pool) < 20:
        raise SystemExit(f"need >= 20 calibration images, have {len(pool)}")
    calib = random.Random(a.seed).sample(sorted(pool), min(a.n_calib, len(pool)))
    import onnx
    side = onnx.load(str(a.onnx)).graph.input[0].type.tensor_type.shape.dim[2].dim_value
    cfg = Config().replace(input_size=side, map_size=side // 8)   # from the ONNX's fixed input shape

    out = a.out
    art = out / "artifacts"
    work = out / "_compile_tmp"
    if a.child:
        compile_stage(a, tools, calib, cfg, work)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)           # skip interpreter teardown; TI's runtime can crash while shutting down
    if not a.skip_compile:
        if art.exists():
            shutil.rmtree(art)
        art.mkdir(parents=True)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        # TI's runtime segfaults while shutting down, after it has written the artifacts. Compile in a
        # child process so that crash cannot kill the checks below.
        rc = subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--child"]).returncode
        if rc != 0:
            print(f"\nnote: compile process exited with code {rc} (TI runtime crash at shutdown); "
                  "checking the artifacts it left behind")
        produced = work / "subgraph_0_tidl_net.bin"
        if not produced.exists() or produced.stat().st_size == 0:
            raise SystemExit("compile produced no subgraph_0_tidl_net.bin, see the log above")
        finalize_artifacts(work, art, out)
    elif not (art / "subgraph_0_tidl_net.bin").exists():
        raise SystemExit(f"--skip-compile needs an existing {art}/subgraph_0_tidl_net.bin")
    check_and_write(a, tools, calib, cfg, art, out)


def compile_stage(a, tools, calib, cfg, work):
    import onnxruntime as ort
    if "TIDLCompilationProvider" not in ort.get_available_providers():
        raise SystemExit(f"TI onnxruntime not active, providers: {ort.get_available_providers()}")
    opts = {
        "platform": "J7",
        "tidl_tools_path": tools,
        "artifacts_folder": str(work),
        "tensor_bits": a.tensor_bits,
        "accuracy_level": a.accuracy_level,
        "debug_level": 1,
        "advanced_options:calibration_frames": len(calib),
        "advanced_options:calibration_iterations": a.iterations,
        "advanced_options:quantization_scale_type": 4,   # from a competitor's working config; confirm in TI docs
        "advanced_options:add_data_convert_ops": 3,      # input/output conversion on the DSP
    }
    if a.output_16bit:
        import onnx
        last = onnx.load(str(a.onnx)).graph.node[-1].output[0]
        opts["advanced_options:output_feature_16bit_names_list"] = last
    print("compile options:", json.dumps(opts, indent=1))
    so = ort.SessionOptions()
    sess = ort.InferenceSession(str(a.onnx), sess_options=so,
                                providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                provider_options=[opts, {}])
    name = sess.get_inputs()[0].name
    for i, p in enumerate(calib):
        sess.run(None, {name: preprocess(imread(p), cfg)})
        if (i + 1) % 10 == 0:
            print(f"calibration {i + 1}/{len(calib)}", flush=True)
    del sess                                          # artifacts are written on teardown


def finalize_artifacts(work, art, out):
    # keep only what the board needs
    keep = ["allowedNode.txt", "onnxrtMetaData.txt"]
    for f in sorted(work.iterdir()):
        if f.name in keep or (f.name.startswith("subgraph_") and f.suffix == ".bin"):
            shutil.copy2(f, art / f.name)
    (out / "_compile_log").mkdir(exist_ok=True)
    for f in work.iterdir():
        if f.suffix in (".txt", ".svg") and f.name not in keep:
            shutil.copy2(f, out / "_compile_log" / f.name)
    shutil.rmtree(work)


def check_and_write(a, tools, calib, cfg, art, out):
    subgraphs = sorted({f.name.split("_tidl")[0] for f in art.glob("subgraph_*_tidl_net.bin")})
    net = art / "subgraph_0_tidl_net.bin"
    magic = net.read_bytes()[:4].hex() if net.exists() else "missing"
    import onnx
    n_onnx = len(onnx.load(str(a.onnx)).graph.node)
    allowed = (art / "allowedNode.txt").read_text().split() if (art / "allowedNode.txt").exists() else []
    # allowedNode.txt: <number of subgraphs>, then per subgraph <node count> followed by that many node ids
    n_allowed, i = 0, 1
    for _ in range(int(allowed[0]) if allowed else 0):
        n_allowed += int(allowed[i])
        i += int(allowed[i]) + 1
    print(f"\nsubgraphs: {subgraphs}  (one = whole network on the accelerator)")
    print(f"subgraph_0_tidl_net.bin magic: {magic}  (expected {EXPECTED_MAGIC})")
    print(f"allowed nodes: {n_allowed} / ONNX nodes: {n_onnx}")

    shutil.copy2(a.onnx, out / "feature_net.onnx")
    (out / "model.json").write_text(json.dumps({
        "version": a.version, "onnx": "feature_net.onnx", "artifacts": "artifacts",
        "input_size": cfg.input_size, "emb_dim": cfg.emb_dim, "map_size": cfg.map_size,
        "mean": list(cfg.mean), "std": list(cfg.std),
        "tidl_tools": os.path.basename(os.path.dirname(tools.rstrip("/"))) or tools,
        "tensor_bits": a.tensor_bits, "calibration_images": len(calib),
        "subgraphs": len(subgraphs), "allowed_nodes": n_allowed, "onnx_nodes": n_onnx,
    }, indent=2) + "\n", encoding="utf-8")
    ok = len(subgraphs) == 1 and magic == EXPECTED_MAGIC
    print("\nRESULT:", "OK" if ok else "CHECK ABOVE (Y1 if several subgraphs; wrong tool version if magic differs)")


if __name__ == "__main__":
    main()
