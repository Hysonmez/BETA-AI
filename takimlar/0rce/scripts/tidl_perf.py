"""On-board accelerator quantification: TIDL vs CPU latency, jitter and host CPU cost, idle and under load.

    python3 scripts/tidl_perf.py --out perf.json [--iterations 2000] [--warmup 100] [--backends tidl,cpu]
                                 [--load-procs N] [--no-load] [--profile-runs 300] [--no-profile]
                                 [--model-dir model] [--probe-timeout 120]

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
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import platform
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


def timed_runs(run: Callable[[], Any], iterations: int, warmup: int) -> Dict[str, Any]:
    """``iterations`` timed calls after ``warmup`` untimed ones; adds process CPU time per call."""
    for _ in range(warmup):
        run()
    lat: List[int] = []
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    for _ in range(iterations):
        t0 = time.perf_counter_ns()
        run()
        lat.append(time.perf_counter_ns() - t0)
    cpu, wall = time.process_time_ns() - cpu0, time.perf_counter_ns() - wall0
    out: Dict[str, Any] = dict(latency_stats(lat))
    out["process_cpu_ms_per_run"] = cpu / 1e6 / max(1, iterations)
    out["process_cpu_share_of_wall"] = cpu / wall if wall > 0 else None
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

    log(f"{name}: boşta {a.iterations} çağrı")
    res["bosta"] = timed_runs(run, a.iterations, a.warmup)
    if a.load_procs > 0:
        log(f"{name}: {a.load_procs} meşgul süreç altında {a.iterations} çağrı")
        with BusyLoad(a.load_procs) as load:
            res["yuk_altinda"] = timed_runs(run, a.iterations, a.warmup)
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
    ap.add_argument("--model-dir", default=str(HERE / "model"))
    ap.add_argument("--backends", default="tidl,cpu", help="comma list of tidl,cpu (default: both)")
    ap.add_argument("--iterations", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--load-procs", type=int, default=None, help="busy-loop processes (default: cores - 1)")
    ap.add_argument("--no-load", action="store_true", help="skip the measurement under load")
    ap.add_argument("--profile-runs", type=int, default=300, help="ONNX Runtime profiler runs (0 = skip)")
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--probe-timeout", type=float, default=120.0, help="TIDL child-process probe limit (s)")
    a = ap.parse_args(argv)
    backends = [b.strip() for b in a.backends.split(",") if b.strip()]
    if not backends or any(b not in ("tidl", "cpu") for b in backends) or a.iterations < 1 or a.warmup < 0:
        print("HATA: --backends yalnızca tidl,cpu; --iterations >= 1; --warmup >= 0", file=sys.stderr)
        return 2
    ncpu = os.cpu_count() or 1
    if a.load_procs is None:
        a.load_procs = max(0, ncpu - 1)
    if a.no_load:
        a.load_procs = 0
    if a.no_profile:
        a.profile_runs = 0

    def log(msg: str) -> None:
        print(f"[tidl_perf] {msg}", file=sys.stderr, flush=True)

    import onnxruntime as ort

    from tiny_aero import __version__
    from tiny_aero.contracts import ModelManifest

    manifest = ModelManifest.load(Path(a.model_dir) / "manifest.json")
    dry = os.environ.get("TINY_AERO_DRY_RUN") == "1"
    out: Dict[str, Any] = {
        "arac": "scripts/tidl_perf.py",
        "tarih_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ortam": {"kart_modeli": _board_model(), "mimari": platform.machine(), "cekirdek_sayisi": ncpu,
                  "python": platform.python_version(), "onnxruntime": ort.__version__,
                  "saglayicilar": list(ort.get_available_providers()), "tiny_aero": __version__,
                  "kuru_calistirma": dry},
        "model": {"surum": manifest.model_version, "giris_sekli": list(manifest.input_shape)},
        "ayarlar": {"iterations": a.iterations, "warmup": a.warmup, "load_procs": a.load_procs,
                    "profile_runs": a.profile_runs, "intra_op_threads": 1},
        "arka_uclar": {},
        "tamamlandi": False,
    }
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:  # whole file rewritten each time (atomic rename): a partial run still leaves valid JSON
        tmp = out_path.with_name(out_path.name + ".tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, out_path)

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
    try:  # relative path only: an absolute one would put the operator's home folder into an archived console
        shown = str(out_path.resolve().relative_to(HERE))
    except ValueError:
        shown = out_path.name
    log(f"yazıldı: {shown}")
    return 0 if any(r.get("durum") == "olculdu" for r in ab.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
