"""Single-history benchmark of the frozen transition model, never an actuator.

Run in a fresh process for each backend. Profile separately from timed passes.
A profile of the TI execution provider alone does not prove a physical board.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

MODEL = "0996cfa50687131326459dc0488281583ba478d404592402c6b2436f691de85c"
WINDOWS = "1238f24e79f356c4b2d3b5581a8790f0678e109014951f7cda0091273a3183bd"
CPU = "CPUExecutionProvider"
TI = "TIDLExecutionProvider"
MODES = ("cpu", "split", "tidl8", "tidl16")
OUTPUTS = ("speed_dps", "width", "probability", "spread")
ARTIFACTS = ("allowedNode.txt", "onnxrtMetaData.txt", "subgraph_0_tidl_net.bin",
             "subgraph_0_tidl_io_1.bin")


def checked(root):
    inventory = json.loads((root / "hashes.json").read_text())
    files = inventory["files"]
    expected = {"core.onnx", "transition.onnx", "pre.onnx", "post.onnx", "windows.npy"}
    expected.update(f"{name}/{part}" for name in MODES[2:] for part in ARTIFACTS)
    if (set(files) != expected or files["transition.onnx"] != MODEL or files["windows.npy"] != WINDOWS):
        raise ValueError("unrecognized model, windows or file list")
    for name in sorted(expected):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != files[name]:
            raise ValueError("checksum mismatch for " + name)
    x = np.load(root / "windows.npy", allow_pickle=False)
    if x.dtype != np.float32 or x.shape != (173, 200, 6) or not np.isfinite(x).all():
        raise ValueError("invalid input windows")
    return inventory, x


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("invalid sample")
    return {"count": values.size, "mean": float(values.mean()), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(values.max())}


def backend(trace, provider, count):
    ops = Counter()
    for e in trace:
        if e.get("cat") == "Node" and e.get("name", "").endswith("_kernel_time"):
            meta = e.get("args", {})
            if meta.get("provider") != provider:
                raise RuntimeError("unexpected provider in kernel trace")
            ops[meta.get("op_name", "?")] += 1
    if not ops or any(v % count for v in ops.values()) or (provider == TI and sum(ops.values()) != count):
        raise RuntimeError("missing or partial kernel evidence")
    return dict(provider=provider, count=count, kernels=dict(ops))


def session(root, graph, engine, profile=None):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    if profile is not None:
        opts.enable_profiling = True
        opts.profile_file_prefix = str(profile)
    providers, options = [CPU], [{}]
    if engine.startswith("tidl"):
        if graph != "core" or TI not in ort.get_available_providers():
            raise RuntimeError("TIDL runtime unavailable")
        cfg = dict(artifacts_folder=str((root / engine).resolve()), debug_level=0)
        if os.getenv("TIDL_TOOLS_PATH"):
            cfg["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
        providers.insert(0, TI)
        options.insert(0, cfg)
    s = ort.InferenceSession(str(root / (graph + ".onnx")), sess_options=opts,
                             providers=providers, provider_options=options)
    s.disable_fallback()
    if s.get_providers()[0] != providers[0]:
        raise RuntimeError("provider fallback")
    return s


class Pipeline:
    """CPU preprocessing and postprocessing with the two MLPs in a single graph."""
    def __init__(self, root, engine):
        self.pre = session(root, "pre", "cpu")
        self.core = session(root, "core", engine)
        self.post = session(root, "post", "cpu")
        self.output_inputs = [item.name for item in self.post.get_inputs()]

    def run(self, row):
        features, scale = self.pre.run(None, {"raw": row[None]})
        start = time.perf_counter_ns()
        y = self.core.run(None, {"x": features.reshape(1, 548, 1, 1)})[0].reshape(1, 30)
        core_ms = (time.perf_counter_ns() - start) * 1e-6
        a, b, c = self.output_inputs
        result = self.post.run(None, {a: y[:, :15], b: y[:, 15:], c: scale})[0][0]
        return result, y[0], core_ms


def profile_check(root, engine, windows, output):
    with TemporaryDirectory(dir=output) as tmp:
        count = 5
        prof = session(root, "transition" if engine == "cpu" else "core", engine, Path(tmp) / "ort")
        if engine != "cpu":
            pre = session(root, "pre", "cpu")
        for row in windows[:count]:
            if engine == "cpu":
                values = {"raw": row[None]}
            else:
                feat = pre.run(None, {"raw": row[None]})[0]
                values = {"x": feat.reshape(1, 548, 1, 1)}
            prof.run(None, values)
        trace = json.loads(Path(prof.end_profiling()).read_text())
        return backend(trace, TI if engine.startswith("tidl") else CPU, count)


def benchmark(root, engine, x, repeats, out):
    """Unprofiled batch-one calls. Reference CPU and error work stays outside the clock."""
    if not 1 <= repeats <= 100:
        raise ValueError("repeats must be 1..100")
    reference = session(root, "transition", "cpu")
    baseline = np.stack([reference.run(None, {"raw": v[None]})[0][0] for v in x])
    check = Pipeline(root, "split")
    control, core, _ = map(np.array, zip(*(check.run(row) for row in x)))
    np.testing.assert_allclose(control, baseline, atol=1e-4, rtol=1e-5)
    del check

    if engine == "cpu":
        def run(row):
            return reference.run(None, {"raw": row[None]})[0][0], None, None
    else:
        pipe = Pipeline(root, engine)
        run = pipe.run
    for row in x[:16]:
        run(row)

    durations, inner, errors, raw_errors, rows = [], [], [], [], []
    for rep in range(repeats):
        for i, row in enumerate(x):
            start = time.perf_counter_ns()
            z, raw, portion = run(row)
            elapsed = (time.perf_counter_ns() - start) * 1e-6
            durations.append(elapsed)
            if portion is not None:
                inner.append(portion)
                raw_errors.append(np.abs(raw.astype("d") - core[i]))
            err = np.abs(z.astype("d") - baseline[i])
            errors.append(err)
            rows.append([rep, i, elapsed, portion, *baseline[i], *z, *err])
    if engine != "cpu":
        del run, pipe
    diff = np.stack(errors)
    report = dict(batch=1, repeats=repeats, histories=len(x), warmup=16,
                  end_to_end_ms=stats(durations), core_ms=stats(inner) if inner else None,
                  raw_mlp_abs_error=stats(raw_errors) if raw_errors else None,
                  absolute_error={k: stats(diff[:, j]) for j, k in enumerate(OUTPUTS)},
                  split_cpu_max_absolute_error=float(np.max(np.abs(control - baseline))))
    with (out / "raw.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["repeat", "history", "total_ms", "core_ms"] +
                        [f"{p}_{name}" for p in ("cpu", "actual", "abs") for name in OUTPUTS])
        writer.writerows(rows)
    return report


def main():
    import onnxruntime as ort
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engine", choices=MODES)
    cli.add_argument("output", type=Path)
    cli.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--environment", required=True, choices=("local", "emulation", "o1"))
    args = cli.parse_args()
    arch = platform.machine().lower()
    if args.environment == "o1" and not (sys.platform == "linux" and arch in ("arm64", "aarch64")):
        cli.error("O1 mode requires the allocated Linux ARM64 board")
    if args.engine.startswith("tidl") and args.environment == "local":
        cli.error("specify emulation or o1 for TIDL")
    if args.environment == "emulation" and arch not in ("x86_64", "amd64"):
        cli.error("TI emulation is x86_64")
    root = args.bundle.resolve()
    inventory, x = checked(root)
    args.output.mkdir(parents=True, exist_ok=False)
    result = benchmark(root, args.engine, x, args.repeats, args.output)
    evidence = profile_check(root, args.engine, x, args.output)
    result.update(engine=args.engine, machine=arch, environment=args.environment, ort=ort.__version__,
                  graph_profile=evidence, model_sha256=MODEL, input_sha256=WINDOWS,
                  core_sha256=inventory["files"]["core.onnx"])
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.engine, args.environment, result["end_to_end_ms"], evidence, flush=True)


if __name__ == "__main__":
    main()
