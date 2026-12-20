"""On-board accelerator quantification: TIDL vs CPU latency, jitter and host CPU cost, idle and under load.

    python3 scripts/tidl_perf.py --out perf.json [--iterations 2000] [--warmup 100] [--backends tidl,cpu]
                                 [--load-procs N] [--no-load] [--profile-runs 300] [--no-profile]
                                 [--model-dir model] [--probe-timeout 120] [--time-budget-s S]
    python3 scripts/tidl_perf.py --out scaling.json --model-dir model --model-dir <bundle>/variants \
                                 --time-budget-s 15 --no-profile          # variant loop (ADR-0025)

What is measured, per backend (the same ONNX model, batch 1, one [1,6,1,128] window per call):
  (a) ``session.run`` wall latency p50/p90/p99/max and jitter (std, p99-p50), plus the process CPU time per
      call (``time.process_time``: how much ARM CPU one inference costs, all in-process threads included),
      once with the machine idle and once while N pure-Python busy-loop processes (default: cores - 1) keep
      the other cores busy (``multiprocessing``, spawn start method: the load processes never touch the
      runtime);
  (b) a split of one run from ONNX Runtime's own profiler (``SessionOptions.enable_profiling``): the
      ``model_run`` time versus the summed kernel time per execution provider. On TIDL the whole graph is
      one fused TIDL kernel, so "model_run - kernels" is the runtime's orchestration overhead around the
      accelerator call. TIDL-internal (C7x) per-layer statistics are not collected: they need TI debug
      tooling that is not part of the board image;
  (c) ``session.run`` overhead on a trivial Identity graph of the same input shape (CPU), only when the
      ``onnx`` package is already installed (nothing is ever installed);
  (d) an N-window batch loop is NOT possible: the model is compiled with a static batch of 1. Reported as
      skipped.

TIDL needs root and /opt/t3-edgeai-env on the O1 (``sudo bash -c "set +u; source /opt/t3-edgeai-env; ..."``,
or let ``scripts/board_session.sh`` run it). When TIDL cannot be opened (no provider, dry run with
TINY_AERO_DRY_RUN=1, development PC) the TIDL entry is written with an explicit status and the CPU part
still runs: such a file is never an O1 accelerator result (``o1_tidl_olcumu`` is false).
Exit code 0 when at least one backend was measured, 1 when none, 2 on bad arguments.

Variant loop (ADR-0025, TIDL vs CPU crossover over width x static batch): ``--model-dir`` may be repeated and
may name a folder whose sub-folders are variants. A variant is either a model folder (``manifest.json``, e.g.
the jury model as the anchor) or a latency-probe folder written by ``training/tidl/scaling_grid.py bundle``
(``probe.json``: ONNX with a static batch B, TIDL artifacts, SHA256 of every file, compile result). With more
than one variant the output is a different file: ``varyantlar`` holds, per variant, the same per-backend
block as the single-model file plus ``pencere_basina`` (per-window cost: per-call p50/p99 and process CPU time
divided by B) and the TIDL/CPU ratios. Every (variant, backend) is measured in its own child process
(``--variant-timeout``), so a native crash or hang in one probe never loses the others. With one model folder
(the default ``model/``) the output schema is unchanged.
``--time-budget-s S`` caps each timed condition at about S seconds: the call count is estimated from the
warm-up calls and clamped to [``--min-iterations``, ``--iterations``]. Without it the count is fixed.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parents[1]
if str(HERE / "src") not in sys.path:
    sys.path.insert(0, str(HERE / "src"))

BATCH_NOTE = ("model statik batch 1 ile derlendi ([1,6,1,128]); N pencerelik toplu döngü bu modelle "
              "mümkün değil")


# ------------------------------------------------------------------------------------------ statistics
def latency_stats(ns: Sequence[int]) -> Dict[str, float]:
    """Wall latency summary in ms; jitter = std and p99 - p50."""
    if not len(ns):
        return {}
    ms = np.asarray(ns, dtype=np.float64) / 1e6
    p50, p90, p99 = (float(np.percentile(ms, q)) for q in (50, 90, 99))
    return {"n": int(ms.size), "mean_ms": float(ms.mean()), "p50_ms": p50, "p90_ms": p90, "p99_ms": p99,
            "min_ms": float(ms.min()), "max_ms": float(ms.max()), "std_ms": float(ms.std()),
            "jitter_p99_p50_ms": p99 - p50}


def budget_iterations(per_call_s: float, budget_s: float, min_iterations: int, max_iterations: int) -> int:
    """Timed call count that fits ``budget_s`` at ``per_call_s`` each, clamped to [min, max]."""
    if per_call_s <= 0:
        return max_iterations
    return int(min(max_iterations, max(min_iterations, int(budget_s / per_call_s))))


def timed_runs(run: Callable[[], Any], iterations: int, warmup: int, budget_s: Optional[float] = None,
               min_iterations: int = 20) -> Dict[str, Any]:
    """``iterations`` timed calls after ``warmup`` untimed ones; adds process CPU time per call.

    With ``budget_s`` the warm-up stops after a quarter of the budget (at least one call) and the timed call
    count is estimated from the warm-up so that the timed calls take about 3/4 of the budget."""
    n_warm = 0
    t_warm = time.perf_counter()
    for _ in range(warmup if budget_s is None else max(1, warmup)):
        run()
        n_warm += 1
        if budget_s is not None and time.perf_counter() - t_warm > 0.25 * budget_s:
            break
    planned = iterations
    if budget_s is not None:
        per_call = (time.perf_counter() - t_warm) / max(1, n_warm)
        planned = budget_iterations(per_call, 0.75 * budget_s, min(min_iterations, iterations), iterations)
    lat: List[int] = []
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    for _ in range(planned):
        t0 = time.perf_counter_ns()
        run()
        lat.append(time.perf_counter_ns() - t0)
    cpu, wall = time.process_time_ns() - cpu0, time.perf_counter_ns() - wall0
    out: Dict[str, Any] = dict(latency_stats(lat))
    out["process_cpu_ms_per_run"] = cpu / 1e6 / max(1, planned)
    out["process_cpu_share_of_wall"] = cpu / wall if wall > 0 else None
    if budget_s is not None:  # only in budget mode: the fixed-count schema stays unchanged
        out["butce_s"] = budget_s
        out["isinma_cagrisi"] = n_warm
        out["olculen_sure_s"] = wall / 1e9
    return out


# ------------------------------------------------------------------------------------------ CPU load
def _busy(ready, start, stop, results) -> None:  # child process: pure Python, never touches the runtime
    ready.put(os.getpid())
    start.wait()
    n = 0
    while not stop.is_set():
        for _ in range(20000):
            pass
        n += 1
    results.put(n)


class BusyLoad:
    """``procs`` busy-loop processes (spawn: no runtime state is inherited). Use as a context manager."""

    def __init__(self, procs: int):
        self.procs = max(0, int(procs))
        self.ctx = mp.get_context("spawn")
        self.loops: List[int] = []
        self.started_s: Optional[float] = None

    def __enter__(self) -> "BusyLoad":
        c = self.ctx
        self.ready, self.results = c.Queue(), c.Queue()
        self.start, self.stop = c.Event(), c.Event()
        self.workers = [c.Process(target=_busy, args=(self.ready, self.start, self.stop, self.results), daemon=True)
                        for _ in range(self.procs)]
        for w in self.workers:
            w.start()
        for _ in self.workers:
            self.ready.get(timeout=60)
        self.start.set()
        self.started_s = time.monotonic()
        time.sleep(0.5)  # let the scheduler settle with the load running
        return self

    def __exit__(self, *exc) -> None:
        self.stop.set()
        for _ in self.workers:
            try:
                self.loops.append(int(self.results.get(timeout=30)))
            except Exception:  # a worker that died is reported by its missing count
                pass
        for w in self.workers:
            w.join(timeout=10)
            if w.is_alive():
                w.terminate()

    def report(self) -> Dict[str, Any]:
        return {"surec": self.procs, "biten_surec": len(self.loops), "dongu_sayilari": self.loops,
                "tur": "saf Python meşgul döngü (multiprocessing, spawn)"}


# ------------------------------------------------------------------------------------------ ORT profiling
def summarize_profile(events: list) -> Dict[str, Any]:
    """model_run vs summed kernel time per provider from an ONNX Runtime profile (chrome trace, µs)."""
    runs = [e["dur"] for e in events if e.get("cat") == "Session" and e.get("name") == "model_run"]
    kernels = [e for e in events if e.get("cat") == "Node" and str(e.get("name", "")).endswith("_kernel_time")]
    if not runs:
        return {"durum": "veri yok", "neden": "profilde model_run olayı yok"}
    n = len(runs)
    by_prov: Dict[str, float] = {}
    by_node: Dict[str, Dict[str, Any]] = {}
    for e in kernels:
        a = e.get("args") or {}
        prov = str(a.get("provider", "?"))
        by_prov[prov] = by_prov.get(prov, 0.0) + float(e.get("dur", 0))
        name = str(e["name"])[: -len("_kernel_time")]
        d = by_node.setdefault(name, {"node": name, "op": a.get("op_name"), "provider": prov, "toplam_us": 0.0})
        d["toplam_us"] += float(e.get("dur", 0))
    run_mean = float(np.mean(runs))
    kern_mean = {p: v / n for p, v in by_prov.items()}
    top = sorted(by_node.values(), key=lambda d: -d["toplam_us"])[:10]
    for d in top:
        d["ortalama_us_calistirma_basina"] = d.pop("toplam_us") / n
    return {"durum": "olculdu", "calistirma": n, "model_run_ortalama_us": run_mean,
            "model_run_p99_us": float(np.percentile(runs, 99)),
            "cekirdek_ortalama_us_saglayici_basina": kern_mean,
            "orkestrasyon_ek_yuku_us": run_mean - sum(kern_mean.values()),
            "en_pahali_dugumler": top}


def ort_profile(onnx_path: Path, providers: list, provider_options: list, shape: Sequence[int],
                runs: int) -> Dict[str, Any]:
    import onnxruntime as ort

    with tempfile.TemporaryDirectory(prefix="tiny-aero-prof.") as td:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        so.enable_profiling = True
        so.profile_file_prefix = str(Path(td) / "ort")
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers,
                                    provider_options=provider_options)
        active = sess.get_providers()
        name = sess.get_inputs()[0].name
        x = np.random.default_rng(1).standard_normal(shape).astype(np.float32)
        for _ in range(runs):
            sess.run(None, {name: x})
        path = sess.end_profiling()
        events = json.loads(Path(path).read_text())
        del sess
    out = summarize_profile(events if isinstance(events, list) else [])
    out["oturum_saglayicilari"] = active
    return out


def trivial_graph_overhead(shape: Sequence[int], iterations: int, warmup: int) -> Dict[str, Any]:
    """CPU ``session.run`` cost of an Identity graph with the model's input shape; needs ``onnx`` already
    installed (never installed here)."""
    try:
        import onnx
        from onnx import TensorProto, helper
    except ImportError:
        return {"durum": "atlandı", "neden": "onnx paketi kurulu değil (hiçbir paket kurulmaz)"}
    import onnxruntime as ort

    shp = [int(d) for d in shape]
    g = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "trivial",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, shp)],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, shp)])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = min(m.ir_version, 8)  # readable by onnxruntime 1.15 (the board runtime)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(m.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
    x = np.zeros(shp, np.float32)
    out = timed_runs(lambda: sess.run(None, {"x": x}), iterations, warmup)
    out["durum"] = "olculdu"
    out["onnx"] = onnx.__version__
    out["aciklama"] = "Identity grafiği, CPU: model hesabı olmadan session.run çağrısının kendi maliyeti"
    return out


# ------------------------------------------------------------------------------------------ backends
def _board_model() -> Optional[str]:
    try:
        return Path("/proc/device-tree/model").read_bytes().replace(b"\0", b"").decode(errors="replace").strip()
    except OSError:
        return None


def open_backend(name: str, model_dir: Path, probe_timeout: float):
    """(model, None) or (None, status dict). TIDL is never attempted in a dry run."""
    from tiny_aero.inference import BackendUnavailable, OnnxModel

    if name == "tidl" and os.environ.get("TINY_AERO_DRY_RUN") == "1":
        return None, {"durum": "atlandı", "neden": "kuru çalıştırma (TINY_AERO_DRY_RUN=1): TIDL denenmez"}
    try:
        return OnnxModel(model_dir, backend=name, probe_timeout_s=probe_timeout), None
    except BackendUnavailable as exc:
        return None, {"durum": "yok", "neden": str(exc)}


def _time_session(name: str, sess, inp: str, shape: List[int], a, log: Callable[[str], None]) -> Dict[str, Any]:
    """Idle and loaded timing of one session (a); the caller adds the profile (b)."""
    res: Dict[str, Any] = {}
    x = np.random.default_rng(0).standard_normal(shape).astype(np.float32)

    def run() -> None:
        sess.run(None, {inp: x})

    budget = getattr(a, "time_budget_s", None)
    min_it = getattr(a, "min_iterations", 20)
    what = f"{a.iterations} çağrı" if budget is None else f"~{budget:g} s (en çok {a.iterations} çağrı)"
    log(f"{name}: boşta {what}")
    res["bosta"] = timed_runs(run, a.iterations, a.warmup, budget, min_it)
    if a.load_procs > 0:
        log(f"{name}: {a.load_procs} meşgul süreç altında {what}")
        with BusyLoad(a.load_procs) as load:
            res["yuk_altinda"] = timed_runs(run, a.iterations, a.warmup, budget, min_it)
        res["yuk"] = load.report()
        b, y = res["bosta"], res["yuk_altinda"]
        res["yuk_etkisi"] = {k: (y[k] / b[k] if b.get(k) else None) for k in ("p50_ms", "p99_ms", "std_ms")}
    else:
        res["yuk_altinda"] = {"durum": "atlandı", "neden": "--no-load ya da tek çekirdek"}
    return res


def measure_backend(name: str, a, log: Callable[[str], None],
                    checkpoint: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    """``checkpoint(res)`` is called with the timing result before profiling opens a second session, so a
    native crash or hang there never loses the idle / under-load timings already on disk."""
    model, status = open_backend(name, Path(a.model_dir), a.probe_timeout)
    if model is None:
        log(f"{name}: {status['durum']} ({status['neden']})")
        return status
    res: Dict[str, Any] = {"durum": "olculdu", "aktif": model.info.active,
                           "oturum_saglayicilari": model.info.session_providers}
    shape = list(model.manifest.input_shape)
    res.update(_time_session(name, model.session, model.input_name, shape, a, log))
    onnx_path = model.model_dir / model.manifest.onnx_file
    art = (model.model_dir / model.manifest.tidl_artifacts_dir) if model.manifest.tidl_artifacts_dir else None
    del model  # release the timed session before the profiling session opens
    gc.collect()
    if checkpoint is not None:
        checkpoint({**res, "ort_profili": {"durum": "yarım", "neden": "profil oturumu henüz bitmedi"}})
    if a.profile_runs > 0:
        log(f"{name}: ONNX Runtime profili ({a.profile_runs} çağrı)")
        if name == "tidl":
            provs = ["TIDLExecutionProvider", "CPUExecutionProvider"]
            opts: list = [{"artifacts_folder": str(art), "debug_level": 0}, {}]
        else:
            provs, opts = ["CPUExecutionProvider"], [{}]
        try:
            res["ort_profili"] = ort_profile(onnx_path, provs, opts, shape, a.profile_runs)
        except Exception as exc:  # profiling is extra evidence; never lose the timing above
            res["ort_profili"] = {"durum": "hata", "neden": f"{type(exc).__name__}: {exc}"}
    else:
        res["ort_profili"] = {"durum": "atlandı", "neden": "--no-profile"}
    return res

# ------------------------------------------------------------------------------------------ variant loop (ADR-0025)
def variant_kind(d: Path) -> Optional[str]:
    """'sonda' (probe.json, latency probe), 'model' (manifest.json) or None."""
    if (d / "probe.json").is_file():
        return "sonda"
    if (d / "manifest.json").is_file():
        return "model"
    return None


def _read_probe(d: Path) -> Dict[str, Any]:
    return json.loads((d / "probe.json").read_text(encoding="utf-8"))


def _variant_sort_key(d: Path):
    try:
        pj = _read_probe(d)
        return (float(pj.get("width_mult", 0)), int(pj.get("batch", 0)), d.name)
    except (OSError, ValueError):
        return (0.0, 0, d.name)


def expand_model_dirs(paths: Sequence[str]) -> List[Path]:
    """Each path is a variant folder itself or a folder whose sub-folders are variants (probes sorted by width
    multiplier, then batch). Order of the given paths is kept."""
    out: List[Path] = []
    for p in paths:
        d = Path(p)
        if variant_kind(d):
            out.append(d)
        elif d.is_dir():
            out.extend(sorted((c for c in d.iterdir() if c.is_dir() and variant_kind(c)), key=_variant_sort_key))
    return out


def variant_meta(d: Path) -> Dict[str, Any]:
    """Descriptive fields of a variant (no absolute path: only the folder name)."""
    if variant_kind(d) == "sonda":
        pj = _read_probe(d)
        return {"id": pj["id"], "dizin": d.name, "tur": "sonda", "batch": int(pj["batch"]),
                "macs_per_window": pj.get("macs_per_window"), "width_mult": pj.get("width_mult"),
                "widths": pj.get("widths"), "derleme": pj.get("compile")}
    from tiny_aero.contracts import ModelManifest

    m = ModelManifest.load(d / "manifest.json")
    extra = m.extra if isinstance(m.extra, dict) else {}
    tidl = extra.get("tidl") if isinstance(extra.get("tidl"), dict) else {}
    return {"id": m.model_version, "dizin": d.name, "tur": "model", "batch": int(m.input_shape[0]),
            "macs_per_window": extra.get("macs"), "macs_kaynagi": "manifest extra.macs",
            "derleme": {"success": bool(tidl.get("subgraphs")), "subgraphs": tidl.get("subgraphs"),
                        "nodes_delegated": tidl.get("nodes_delegated"), "nodes_total": tidl.get("nodes_total")}}


def open_probe(d: Path, name: str):
    """(session, info) or (None, status dict) for a probe folder. Every file is checked against probe.json."""
    import onnxruntime as ort
    from tiny_aero.inference import sha256_file

    pj = _read_probe(d)
    root = d.resolve()
    onnx_path = (root / pj["onnx_file"]).resolve()
    if not onnx_path.is_relative_to(root) or not onnx_path.is_file() or sha256_file(onnx_path) != pj["onnx_sha256"]:
        return None, {"durum": "hata", "neden": "ONNX dosyası yok ya da SHA256 probe.json ile tutmuyor"}
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    if name == "cpu":
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        return sess, {"onnx": onnx_path, "providers": ["CPUExecutionProvider"], "options": [{}]}
    if os.environ.get("TINY_AERO_DRY_RUN") == "1":
        return None, {"durum": "atlandı", "neden": "kuru çalıştırma (TINY_AERO_DRY_RUN=1): TIDL denenmez"}
    comp = pj.get("compile") or {}
    if not comp.get("success"):
        return None, {"durum": "derlenmedi", "neden": "TIDL derlemesi başarısız; derleme kaydına bakın",
                      "derleme": comp}
    avail = list(ort.get_available_providers())
    if "TIDLExecutionProvider" not in avail:
        return None, {"durum": "yok", "neden": f"TIDLExecutionProvider not available (providers: {avail})"}
    art = (root / str(pj.get("tidl_artifacts_dir") or "artifacts")).resolve()
    if not art.is_relative_to(root) or not art.is_dir():
        return None, {"durum": "hata", "neden": "TIDL artefakt klasörü yok"}
    for rel, digest in dict(pj.get("tidl_files") or {}).items():
        f = (art / rel).resolve()
        if not f.is_relative_to(art) or not f.is_file() or sha256_file(f) != digest:
            return None, {"durum": "hata", "neden": f"TIDL artefaktı yok ya da değişmiş: {rel}"}
    opts = {"artifacts_folder": str(art), "debug_level": 0}
    try:
        sess = ort.InferenceSession(str(onnx_path), sess_options=so,
                                    providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                    provider_options=[opts, {}])
        if "TIDLExecutionProvider" not in sess.get_providers():
            return None, {"durum": "yok", "neden": "oturum açıldı ama TIDLExecutionProvider etkin değil"}
        inp = sess.get_inputs()[0]
        y = sess.run(None, {inp.name: np.zeros([int(v) for v in inp.shape], np.float32)})[0]
        if not np.all(np.isfinite(y)):
            return None, {"durum": "hata", "neden": "TIDL oturumu sonlu olmayan çıktı verdi"}
    except Exception as exc:  # provider errors become an explicit status, never a CPU fallback
        return None, {"durum": "hata", "neden": f"TIDL oturumu açılamadı: {type(exc).__name__}: {exc}"}
    return sess, {"onnx": onnx_path, "providers": ["TIDLExecutionProvider", "CPUExecutionProvider"],
                  "options": [opts, {}]}


def output_check(sess, onnx_path: Path, inp: str, shape: List[int]) -> Dict[str, Any]:
    """Informational TIDL vs CPU check on one fixed call (normal inputs, seed 1), after the timing: overall and
    per-slot differences, argmax agreement, slot-order match and, for batch > 1, how much a window's output
    changes when it moves one slot (``slot_shift_max_abs_diff``). Not part of the ADR-0025 decision rule."""
    import importlib

    import onnxruntime as ort

    tdir = str(HERE / "training" / "tidl")
    if tdir not in sys.path:
        sys.path.insert(0, tdir)
    sg = importlib.import_module("scaling_grid")  # output_agreement: the same metric as the x86 emulation check
    b = int(shape[0])
    x = np.random.default_rng(1).standard_normal(shape).astype(np.float32)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.log_severity_level = 3
    cpu = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    ref = np.asarray(cpu.run(None, {inp: x})[0]).reshape(b, -1)
    out = np.asarray(sess.run(None, {inp: x})[0]).reshape(b, -1)
    res: Dict[str, Any] = {"girdi": "normal dağılım, tohum 1, tek çağrı", "batch": b}
    res.update(sg.output_agreement(ref, out, b))
    if b > 1:
        moved = np.roll(np.asarray(sess.run(None, {inp: np.roll(x, 1, axis=0)})[0]).reshape(b, -1), -1, axis=0)
        res["slot_shift_max_abs_diff"] = float(np.abs(moved - out).max())
    res["not"] = "bilgi amaçlı (ön kayıttan sonra eklendi); ADR-0025 kesişim kararına girmez"
    return res


def measure_variant_backend(d: Path, name: str, a, log: Callable[[str], None]) -> Dict[str, Any]:
    """One (variant, backend): the same blocks as the single-model file (idle, under load, profile)."""
    if variant_kind(d) == "model":
        import copy

        b = copy.copy(a)
        b.model_dir = str(d)
        return measure_backend(name, b, log)
    sess, info = open_probe(d, name)
    if sess is None:
        log(f"{d.name}/{name}: {info['durum']} ({info['neden']})")
        return info
    res: Dict[str, Any] = {"durum": "olculdu", "aktif": name, "oturum_saglayicilari": list(sess.get_providers())}
    inp = sess.get_inputs()[0]
    shape = [int(v) for v in inp.shape]
    res.update(_time_session(f"{d.name}/{name}", sess, inp.name, shape, a, log))
    if name == "tidl":  # after the timing, so the pre-registered timing protocol is untouched
        try:
            res["cikti_denetimi"] = output_check(sess, info["onnx"], inp.name, shape)
        except Exception as exc:  # extra evidence only; never lose the timing above
            res["cikti_denetimi"] = {"durum": "hata", "neden": f"{type(exc).__name__}: {exc}"}
    del sess
    gc.collect()
    if a.profile_runs > 0:
        try:
            res["ort_profili"] = ort_profile(info["onnx"], info["providers"], info["options"], shape, a.profile_runs)
        except Exception as exc:  # extra evidence only
            res["ort_profili"] = {"durum": "hata", "neden": f"{type(exc).__name__}: {exc}"}
    else:
        res["ort_profili"] = {"durum": "atlandı", "neden": "--no-profile"}
    return res


def per_window(res: Dict[str, Any], batch: int) -> Dict[str, Any]:
    """Per-window cost: per-call p50/p99 and process CPU time divided by the static batch."""
    out: Dict[str, Any] = {}
    for cond in ("bosta", "yuk_altinda"):
        c = res.get(cond) or {}
        if isinstance(c.get("p50_ms"), float):
            out[cond] = {"p50_ms": c["p50_ms"] / batch, "p99_ms": c["p99_ms"] / batch,
                         "process_cpu_ms": c["process_cpu_ms_per_run"] / batch}
    return out


def _kill_group(proc: "subprocess.Popen") -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def run_child(d: Path, backend: str, a, log: Callable[[str], None]) -> Dict[str, Any]:
    """Measure one (variant, backend) in a child process in its own process group: a native crash or hang
    (or a busy-load process left behind) is killed with the whole group and becomes an error record."""
    with tempfile.TemporaryDirectory(prefix="tiny-aero-var.") as td:
        res_path, err_path = Path(td) / "r.json", Path(td) / "err.txt"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--_variant", str(d), "--_backend", backend,
               "--out", str(res_path), "--iterations", str(a.iterations), "--warmup", str(a.warmup),
               "--load-procs", str(a.load_procs), "--profile-runs", str(a.profile_runs),
               "--probe-timeout", str(a.probe_timeout), "--min-iterations", str(a.min_iterations)]
        if a.time_budget_s is not None:
            cmd += ["--time-budget-s", str(a.time_budget_s)]
        rc: Optional[int] = None
        with open(err_path, "w", encoding="utf-8") as ef:
            proc = subprocess.Popen(cmd, stdout=ef, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = proc.wait(timeout=a.variant_timeout)
            except subprocess.TimeoutExpired:
                _kill_group(proc)
                proc.wait()
            finally:
                _kill_group(proc)  # leftovers (load processes of a crashed child) never skew the next variant
        lines = err_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for ln in lines:
            if ln.startswith("[tidl_perf]"):
                print(ln, file=sys.stderr, flush=True)
        if rc is None:
            return {"durum": "hata", "neden": f"alt süreç {a.variant_timeout:.0f} s içinde bitmedi (öldürüldü)"}
        if res_path.is_file():
            try:
                return json.loads(res_path.read_text(encoding="utf-8"))["sonuc"]
            except (ValueError, KeyError):
                pass
        tail = " | ".join(x.strip() for x in lines[-3:] if x.strip())
        return {"durum": "hata", "neden": f"alt süreç çıkış kodu {rc}: {tail}"}


def finish_variant(v: Dict[str, Any]) -> None:
    """Adds per-window costs and TIDL/CPU ratios to a measured variant (in place)."""
    ab = v.get("arka_uclar") or {}
    batch = int(v.get("batch") or 1)
    v["pencere_basina"] = {b: per_window(r, batch) for b, r in ab.items()
                           if isinstance(r, dict) and r.get("durum") == "olculdu"}
    if all(isinstance(ab.get(k), dict) and ab[k].get("durum") == "olculdu" for k in ("tidl", "cpu")):
        v["karsilastirma"] = compare(ab["tidl"], ab["cpu"])


def compare(t: Dict[str, Any], c: Dict[str, Any]) -> Dict[str, Any]:
    """TIDL / CPU ratios (> 1: TIDL slower or costlier)."""
    out: Dict[str, Any] = {}
    for cond in ("bosta", "yuk_altinda"):
        tt, cc = t.get(cond) or {}, c.get(cond) or {}
        out[cond] = {k: (tt[k] / cc[k] if isinstance(tt.get(k), float) and cc.get(k) else None)
                     for k in ("p50_ms", "p99_ms", "std_ms", "process_cpu_ms_per_run")}
    out["aciklama"] = "TIDL / CPU oranı; 1'den büyük = TIDL daha yavaş ya da ARM CPU'ya daha pahalı"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--out", required=True, help="JSON output path")
    ap.add_argument("--model-dir", action="append", default=None,
                    help="model folder (default: model/); repeat it, or name a folder of variant folders, for the "
                         "variant loop (ADR-0025)")
    ap.add_argument("--backends", default="tidl,cpu", help="comma list of tidl,cpu (default: both)")
    ap.add_argument("--iterations", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--load-procs", type=int, default=None, help="busy-loop processes (default: cores - 1)")
    ap.add_argument("--no-load", action="store_true", help="skip the measurement under load")
    ap.add_argument("--profile-runs", type=int, default=300, help="ONNX Runtime profiler runs (0 = skip)")
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--probe-timeout", type=float, default=120.0, help="TIDL child-process probe limit (s)")
    ap.add_argument("--time-budget-s", type=float, default=None,
                    help="cap each timed condition at about S seconds (call count from the warm-up)")
    ap.add_argument("--min-iterations", type=int, default=20, help="lower bound of the budgeted call count")
    ap.add_argument("--variant-timeout", type=float, default=None,
                    help="variant loop: limit per (variant, backend) child process in s "
                         "(default 4 x budget + 240 with --time-budget-s, else 3600)")
    ap.add_argument("--_variant", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_backend", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    backends = [b.strip() for b in a.backends.split(",") if b.strip()]
    if not backends or any(b not in ("tidl", "cpu") for b in backends) or a.iterations < 1 or a.warmup < 0 \
            or a.min_iterations < 1 or (a.time_budget_s is not None and a.time_budget_s <= 0):
        print("HATA: --backends yalnızca tidl,cpu; --iterations >= 1; --warmup >= 0; --min-iterations >= 1; "
              "--time-budget-s > 0", file=sys.stderr)
        return 2
    if a.variant_timeout is None:
        a.variant_timeout = 4 * a.time_budget_s + 240 if a.time_budget_s is not None else 3600.0
    ncpu = os.cpu_count() or 1
    if a.load_procs is None:
        a.load_procs = max(0, ncpu - 1)
    if a.no_load:
        a.load_procs = 0
    if a.no_profile:
        a.profile_runs = 0

    def log(msg: str) -> None:
        print(f"[tidl_perf] {msg}", file=sys.stderr, flush=True)

    out_path = Path(a.out)
    if a._variant:  # child of the variant loop: one (variant, backend), result file only
        res = measure_variant_backend(Path(a._variant), a._backend or "cpu", a, log)
        out_path.write_text(json.dumps({"sonuc": res}, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0

    dirs = expand_model_dirs(a.model_dir or [str(HERE / "model")])
    if not dirs:
        print("HATA: --model-dir içinde manifest.json ya da probe.json olan klasör yok", file=sys.stderr)
        return 2
    loop = len(dirs) > 1 or variant_kind(dirs[0]) == "sonda"

    import onnxruntime as ort

    from tiny_aero import __version__
    from tiny_aero.contracts import ModelManifest

    dry = os.environ.get("TINY_AERO_DRY_RUN") == "1"
    out: Dict[str, Any] = {
        "arac": "scripts/tidl_perf.py",
        "tarih_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ortam": {"kart_modeli": _board_model(), "mimari": platform.machine(), "cekirdek_sayisi": ncpu,
                  "python": platform.python_version(), "onnxruntime": ort.__version__,
                  "saglayicilar": list(ort.get_available_providers()), "tiny_aero": __version__,
                  "kuru_calistirma": dry},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:  # whole file rewritten each time (atomic rename): a partial run still leaves valid JSON
        tmp = out_path.with_name(out_path.name + ".tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, out_path)

    if loop:
        return variant_loop(a, dirs, backends, out, save, log, dry, shown_path(out_path))

    a.model_dir = str(dirs[0])
    manifest = ModelManifest.load(Path(a.model_dir) / "manifest.json")
    out["model"] = {"surum": manifest.model_version, "giris_sekli": list(manifest.input_shape)}
    out["ayarlar"] = {"iterations": a.iterations, "warmup": a.warmup, "load_procs": a.load_procs,
                      "profile_runs": a.profile_runs, "intra_op_threads": 1}
    if a.time_budget_s is not None:
        out["ayarlar"].update(time_budget_s=a.time_budget_s, min_iterations=a.min_iterations)
    out["arka_uclar"] = {}
    out["tamamlandi"] = False

    for b in backends:
        def checkpoint(partial: Dict[str, Any], b: str = b) -> None:
            out["arka_uclar"][b] = partial
            save()

        out["arka_uclar"][b] = measure_backend(b, a, log, checkpoint)
        save()
    ab = out["arka_uclar"]
    if all(isinstance(ab.get(k), dict) and ab[k].get("durum") == "olculdu" for k in ("tidl", "cpu")):
        out["karsilastirma"] = compare(ab["tidl"], ab["cpu"])
    log("boş graf ek yükü")
    out["bos_graf_ek_yuku"] = trivial_graph_overhead(manifest.input_shape, a.iterations, a.warmup)
    out["toplu_dongu"] = {"durum": "atlandı", "neden": BATCH_NOTE}
    tidl_ok = isinstance(ab.get("tidl"), dict) and ab["tidl"].get("durum") == "olculdu"
    out["o1_tidl_olcumu"] = bool(tidl_ok and not dry)
    if not out["o1_tidl_olcumu"]:
        out["uyari"] = ("TIDL ölçülmedi ya da kuru çalıştırma: bu dosya O1 hızlandırıcı ölçümü DEĞİLDİR "
                        "(yalnızca yazılımın sınaması)")
    out["tamamlandi"] = True
    save()
    for b, r in ab.items():
        if r.get("durum") == "olculdu":
            i = r["bosta"]
            y = r.get("yuk_altinda") or {}
            log(f"{b.upper()}: boşta p50 {i['p50_ms']:.3f} ms p99 {i['p99_ms']:.3f} ms; "
                + (f"yük altında p50 {y['p50_ms']:.3f} ms p99 {y['p99_ms']:.3f} ms" if "p50_ms" in y else "yük yok"))
        else:
            log(f"{b.upper()}: {r.get('durum')} ({r.get('neden')})")
    log(f"yazıldı: {shown_path(out_path)}")
    return 0 if any(r.get("durum") == "olculdu" for r in ab.values()) else 1


def shown_path(out_path: Path) -> str:
    """Relative path only: an absolute one would put the operator's home folder into an archived console."""
    try:
        return str(out_path.resolve().relative_to(HERE))
    except ValueError:
        return out_path.name


def variant_loop(a, dirs: List[Path], backends: List[str], out: Dict[str, Any], save: Callable[[], None],
                 log: Callable[[str], None], dry: bool, shown: str) -> int:
    """ADR-0025 loop: every (variant, backend) in its own child process; the file is rewritten after each."""
    out["kip"] = "varyant_dongusu"
    out["ayarlar"] = {"iterations": a.iterations, "warmup": a.warmup, "load_procs": a.load_procs,
                      "profile_runs": a.profile_runs, "intra_op_threads": 1, "time_budget_s": a.time_budget_s,
                      "min_iterations": a.min_iterations, "variant_timeout_s": a.variant_timeout,
                      "backends": backends}
    out["varyantlar"] = []
    out["tamamlandi"] = False
    t0 = time.monotonic()
    for i, d in enumerate(dirs, 1):
        try:
            v: Dict[str, Any] = variant_meta(d)
        except Exception as exc:  # a broken variant folder is a result, the loop goes on
            v = {"id": d.name, "dizin": d.name, "durum": "hata", "neden": f"{type(exc).__name__}: {exc}"}
            out["varyantlar"].append(v)
            save()
            continue
        v["arka_uclar"] = {}
        out["varyantlar"].append(v)
        for b in backends:
            log(f"[{i}/{len(dirs)}] {v['id']} (batch {v.get('batch')}) / {b}")
            v["arka_uclar"][b] = run_child(d, b, a, log)
            finish_variant(v)
            save()
    out["sure_s"] = time.monotonic() - t0
    measured = [v for v in out["varyantlar"] if (v.get("arka_uclar") or {}).get("tidl", {}).get("durum") == "olculdu"]
    # an ARM board with a device-tree model is required too: on an x86 host TIDL runs as PC emulation
    on_board = platform.machine() == "aarch64" and bool(out["ortam"].get("kart_modeli"))
    out["o1_tidl_olcumu"] = bool(measured and not dry and on_board)
    if not out["o1_tidl_olcumu"]:
        out["uyari"] = ("TIDL ölçülmedi, kuru çalıştırma ya da kart dışı (x86 emülasyonu): bu dosya O1 hızlandırıcı "
                        "ölçümü DEĞİLDİR (yalnızca yazılımın sınaması)")
    out["tamamlandi"] = True
    save()
    for v in out["varyantlar"]:
        pw = v.get("pencere_basina") or {}
        parts = [f"{b.upper()} {pw[b]['bosta']['p50_ms']:.4f} ms/pencere" for b in ("tidl", "cpu")
                 if "bosta" in (pw.get(b) or {})]
        log(f"{v['id']}: " + ("; ".join(parts) if parts else "ölçüm yok"))
    log(f"yazıldı: {shown}")
    return 0 if any(r.get("durum") == "olculdu" for v in out["varyantlar"]
                    for r in (v.get("arka_uclar") or {}).values()) else 1


if __name__ == "__main__":
    sys.exit(main())
