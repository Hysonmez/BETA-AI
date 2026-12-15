#!/usr/bin/env python3
"""ADR-0025 latency probes: TIDL vs CPU crossover over model width x static batch.

Run from the team folder. The probes are seeded, UNTRAINED TinyMotionNet variants: latency probes only, never a
model, no accuracy claim. Large artefacts stay under --work (default ~/code/tiny-aero-data/tidl_out/scaling);
only small reports go into benchmarks/tidl_olcekleme/.

  python3 training/tidl/scaling_grid.py export                      # dev machine (torch): ONNX + grid.json
  python3 training/tidl/scaling_grid.py compile --host <ssh-alias> --calib <train_calib.npy>
                                                                    # x86 Docker host: TIDL compile, failures kept
  python3 training/tidl/scaling_grid.py batch1-check --old A --old B --new C --out <json>
  python3 training/tidl/scaling_grid.py bundle                      # board bundle (.tar.gz) + repo reports
  python3 training/tidl/scaling_grid.py report --perf <tidl_perf variant-loop json> --out <dir> [--no-plot]
  python3 /work/tidl/scaling_grid.py emulate --dir <compile out dir> --inputs <npy>   # inside the container

`report` needs only numpy (it runs on the board); matplotlib is optional (plot skipped without it).
The crossover rule is ADR-0025's: primary condition idle; TIDL "wins" a variant when its p50 per window is
strictly below the CPU p50 per window; only fully delegated probes count; no win anywhere = "no crossover in
the grid".
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # team folder
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE_WIDTHS = (16, 32, 64)
KERNELS = (7, 5, 3)
WIDTH_MULTS = (1, 2, 4, 8)
BATCHES = (1, 8, 32)
N_CLASSES = 3
WINDOW = 128
SEED_BASE = 20261215
INPUT_NAME = "imu"
DEFAULT_WORK = Path("~/code/tiny-aero-data/tidl_out/scaling").expanduser()
BENCH = ROOT / "benchmarks" / "tidl_olcekleme"
BUNDLE_NAME = "tidl_scaling_bundle"
REMOTE = "tiny-aero-work/scaling"
ARTIFACT_RE = re.compile(r"^(allowedNode\.txt|onnxrtMetaData\.txt|subgraph_\d+_tidl_(net|io_\d+)\.bin)$")
PROBE_NOTE = "ADR-0025 gecikme sondası: tohumlu, EĞİTİLMEMİŞ ağırlıklar; model değildir, doğruluk iddiası yoktur"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------ grid
def variant_id(mult: int, batch: int) -> str:
    return f"w{mult}_b{batch}"


def grid_spec(mults: Sequence[int] = WIDTH_MULTS, batches: Sequence[int] = BATCHES) -> List[Dict[str, Any]]:
    """The pre-registered grid (ADR-0025): every width multiplier x every static batch."""
    out = []
    for m in mults:
        widths = [w * m for w in BASE_WIDTHS]
        for b in batches:
            out.append({"id": variant_id(m, b), "width_mult": m, "widths": widths, "kernels": list(KERNELS),
                        "batch": b, "seed": SEED_BASE + m, "macs_per_window": macs_per_window(widths)})
    return out


def macs_per_window(widths: Sequence[int], kernels: Sequence[int] = KERNELS, window: int = WINDOW,
                    n_classes: int = N_CLASSES, in_ch: int = 6, pool: bool = True) -> int:
    """Same count as training.tinymotionnet.count_macs (conv + linear, (1,2) pool after every block but the
    last), without torch so that it also runs on the board."""
    macs, w, cin = 0, window, in_ch
    for i, (c, k) in enumerate(zip(widths, kernels)):
        macs += cin * c * k * w
        if pool and i < len(widths) - 1:
            w //= 2
        cin = c
    return macs + cin * n_classes


# ------------------------------------------------------------------------------------------ export (torch)
def export_grid(work: Path, mults: Sequence[int], batches: Sequence[int]) -> Dict[str, Any]:
    import onnx
    import onnxruntime as ort
    import torch

    from training.export_onnx import OPSET, fold_bn
    from training.tinymotionnet import TinyMotionNet, count_macs, count_params

    (work / "onnx").mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(0)
    for m in mults:
        spec = [s for s in grid_spec([m], batches)]
        torch.manual_seed(SEED_BASE + m)
        ref = TinyMotionNet(N_CLASSES, widths=spec[0]["widths"], kernels=KERNELS, pool=True).eval()
        params = count_params(ref)
        assert count_macs(ref, WINDOW) == spec[0]["macs_per_window"]
        folded = TinyMotionNet(N_CLASSES, widths=spec[0]["widths"], kernels=KERNELS, pool=True)
        folded.load_state_dict(ref.state_dict())
        folded = fold_bn(folded).eval()
        b1_path: Optional[Path] = None
        for s in spec:
            path = work / "onnx" / f"{s['id']}.onnx"
            torch.onnx.export(folded, torch.zeros(s["batch"], 6, 1, WINDOW), str(path), input_names=[INPUT_NAME],
                              output_names=["logits"], opset_version=OPSET, do_constant_folding=True,
                              dynamic_axes=None)
            mp = onnx.load(str(path))
            onnx.checker.check_model(mp)
            x = rng.standard_normal((s["batch"], 6, 1, WINDOW)).astype(np.float32)
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            y = sess.run(None, {INPUT_NAME: x})[0]
            with torch.no_grad():
                yt = ref(torch.from_numpy(x)).numpy()
            row = dict(s)
            row.update(params=params, onnx=f"onnx/{s['id']}.onnx", onnx_sha256=sha256_file(path),
                       onnx_bytes=path.stat().st_size, onnx_ir_version=int(mp.ir_version), opset=OPSET,
                       input_shape=[s["batch"], 6, 1, WINDOW], output_shape=list(y.shape),
                       max_abs_diff_vs_torch=float(np.abs(y - yt).max()))
            if s["batch"] == 1:
                b1_path = path
            elif b1_path is not None:  # batch semantics: one batch-B call == B batch-1 calls (CPU)
                s1 = ort.InferenceSession(str(b1_path), providers=["CPUExecutionProvider"])
                y1 = np.concatenate([s1.run(None, {INPUT_NAME: x[i:i + 1]})[0] for i in range(s["batch"])])
                row["max_abs_diff_vs_batch1_calls"] = float(np.abs(y - y1).max())
            rows.append(row)
            print(f"{s['id']}: {params} params, {s['macs_per_window']} MAC/window, torch diff "
                  f"{row['max_abs_diff_vs_torch']:.2e}", flush=True)
    grid = {"adr": "docs/adr/0025-tidl-scaling.md", "not": PROBE_NOTE, "base_widths": list(BASE_WIDTHS),
            "kernels": list(KERNELS), "classes": N_CLASSES, "window": WINDOW, "pool": True, "opset": OPSET,
            "seed_rule": "torch.manual_seed(20261215 + width_mult), PyTorch default init, BatchNorm folded",
            "torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
            "variants": rows}
    write_json(work / "grid.json", grid)
    return grid


# ------------------------------------------------------------------------------------------ compile (ssh + docker)
def docker_tag() -> str:
    """Same tag rule as training/tidl/run_on_host.sh: Dockerfile SHA256 prefix."""
    return "tiny-aero-tidl:11_00_06_00-" + sha256_file(ROOT / "training" / "tidl" / "Dockerfile")[:12]


def container_script(variants: Sequence[Dict[str, Any]], frames: int, timeout_s: int) -> str:
    """Bash run inside the TIDL container: one compile (+ emulation check) per probe; every exit code is kept,
    a failing probe never stops the loop."""
    lines = ["cd /work/out"]
    for v in variants:
        vid, b = v["id"], int(v["batch"])
        lines.append(
            f"rm -rf {vid}; timeout {timeout_s} python3 /work/tidl/compile_tidl.py --onnx /work/models/{vid}.onnx "
            f"--out-dir /work/out/{vid} --calib-npy /work/models/train_calib.npy --frames {frames} "
            f"--tensor-bits 8 --batch {b} > /work/out/{vid}.run.log 2>&1; echo $? > /work/out/{vid}.rc; "
            f"if [ \"$(cat /work/out/{vid}.rc)\" = 0 ]; then timeout {timeout_s} python3 /work/tidl/scaling_grid.py "
            f"emulate --dir /work/out/{vid} --inputs /work/models/train_calib.npy >> /work/out/{vid}.run.log 2>&1; "
            f"echo $? > /work/out/{vid}.emu.rc; fi; echo \"{vid} rc=$(cat /work/out/{vid}.rc)\"")
    return "\n".join(lines) + "\n"


def compile_remote(work: Path, host: str, calib: Path, frames: int, only: Optional[Sequence[str]],
                   timeout_s: int) -> int:
    grid = load_json(work / "grid.json")
    variants = [v for v in grid["variants"] if not only or v["id"] in only]
    tag = docker_tag()
    tidl_dir = ROOT / "training" / "tidl"

    def run(cmd: List[str], **kw) -> subprocess.CompletedProcess:
        print("+", " ".join(shlex.quote(c) for c in cmd[:3]), "...", flush=True)
        return subprocess.run(cmd, check=True, **kw)

    prov = compile_provenance(calib)  # hashed before anything is copied
    run(["ssh", host, f"mkdir -p {REMOTE}/tidl {REMOTE}/models {REMOTE}/out"])
    run(["scp", "-q", str(tidl_dir / "compile_tidl.py"), str(Path(__file__).resolve()), str(tidl_dir / "Dockerfile"),
         f"{host}:{REMOTE}/tidl/"])
    run(["scp", "-q", str(calib), f"{host}:{REMOTE}/models/train_calib.npy"])
    run(["scp", "-q", *[str(work / v["onnx"]) for v in variants], f"{host}:{REMOTE}/models/"])
    script = container_script(variants, frames, timeout_s)
    remote = (
        f"set -euo pipefail; cd {REMOTE}; "
        f"docker image inspect {tag} >/dev/null 2>&1 || docker build -q -t {tag} tidl; "
        f"docker run --rm -i --cpus=4 --memory=6g --shm-size=1g --network=none -u $(id -u):$(id -g) "
        f"-e HOME=/work/out -w /work/out -v $PWD/models:/work/models:ro -v $PWD/out:/work/out "
        f"-v $PWD/tidl:/work/tidl:ro {tag} bash -s; "
        f"find out -maxdepth 2 -name tempDir -type d -exec rm -rf {{}} +")
    t0 = time.time()
    run(["ssh", host, remote], input=script.encode())
    wall = time.time() - t0
    dst = work / "compiled"
    dst.mkdir(parents=True, exist_ok=True)
    run(["rsync", "-a", "--exclude", "tempDir", f"{host}:{REMOTE}/out/", f"{dst}/"])
    write_json(work / "compile_run.json", {"host_alias": "x86 Docker host (TIDL_HOST)", "image": tag,
                                           "frames": frames, "timeout_s": timeout_s, "wall_s": round(wall, 1),
                                           "variants": [v["id"] for v in variants],
                                           "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                           "kaynak_sha256": prov})
    return 0


def compile_provenance(calib: Path) -> Dict[str, str]:
    """SHA256 of exactly what the compile host receives: the calibration file and the scripts copied by scp."""
    tidl_dir = ROOT / "training" / "tidl"
    out = {"kalibrasyon": sha256_file(calib), "kalibrasyon_adi": calib.name}
    for f in (tidl_dir / "compile_tidl.py", Path(__file__).resolve(), tidl_dir / "Dockerfile"):
        out[f.name] = sha256_file(f)
    return out


# ------------------------------------------------------------------------------------------ emulate (container)
def output_agreement(ref: np.ndarray, out: np.ndarray, batch: int) -> Dict[str, Any]:
    """TIDL vs CPU outputs ``[N, C]`` from N // batch calls of ``batch`` windows (rows in call order).

    Overall and per-slot differences, argmax agreement, and a slot-order check for batch > 1: is every TIDL row
    closest (max-abs) to the CPU row of the same window among the windows of its own call? That check only means
    something when the CPU outputs of different windows are clearly apart (``other_window_mean_diff`` well above
    ``same_window_mean_diff``); untrained probes can give nearly constant logits."""
    ref = np.asarray(ref, np.float64).reshape(len(ref), -1)
    out = np.asarray(out, np.float64).reshape(len(out), -1)
    n = len(ref)
    diff = np.abs(ref - out)
    span = float(ref.max() - ref.min()) or 1.0
    slots = np.arange(n) % batch
    res: Dict[str, Any] = {
        "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
        "max_abs_diff_rel_to_logit_range": float(diff.max() / span),
        "argmax_agreement": float(np.mean(ref.argmax(1) == out.argmax(1))),
        "slot_max_abs_diff": [float(diff[slots == s].max()) for s in range(batch) if np.any(slots == s)],
    }
    if batch > 1:
        d = np.abs(out[:, None, :] - ref[None, :, :]).max(-1)  # [N, N]: TIDL row i vs CPU row j
        call = np.arange(n) // batch
        same_call = call[:, None] == call[None, :]
        eye = np.eye(n, dtype=bool)
        res["slot_order_match"] = float(np.mean(np.where(same_call, d, np.inf).argmin(1) == np.arange(n)))
        res["same_window_mean_diff"] = float(d[eye].mean())
        other = same_call & ~eye
        res["other_window_mean_diff"] = float(d[other].mean()) if other.any() else None
    return res


def emulate(out_dir: Path, inputs: Path, name: str = "emulate_report.json") -> int:
    """x86 TIDL emulation vs ONNX Runtime CPU on [N,6,1,128] windows grouped into the model's static batch."""
    import onnxruntime as rt

    model = out_dir / "model.onnx"
    art = out_dir / "artifacts"
    x = np.load(inputs).astype(np.float32)
    cpu = rt.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    inp = cpu.get_inputs()[0]
    b = int(inp.shape[0])
    n = (x.shape[0] // b) * b
    tidl = rt.InferenceSession(str(model), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                               provider_options=[{"artifacts_folder": str(art)}, {}])
    ref, emu, moved = [], [], []
    for i in range(0, n, b):
        xi = x[i:i + b]
        ref.append(cpu.run(None, {inp.name: xi})[0].reshape(b, -1))
        emu.append(tidl.run(None, {inp.name: xi})[0].reshape(b, -1))
        if b > 1:  # same windows, each moved one slot later: is a window's output independent of its slot?
            moved.append(np.roll(tidl.run(None, {inp.name: np.roll(xi, 1, axis=0)})[0].reshape(b, -1), -1, axis=0))
    res: Dict[str, Any] = {"inputs": inputs.name, "windows": int(n), "batch": b, "calls": int(n // b)}
    res.update(output_agreement(np.concatenate(ref), np.concatenate(emu), b))
    if moved:
        res["slot_shift_max_abs_diff"] = float(np.abs(np.concatenate(moved) - np.concatenate(emu)).max())
    res["providers_tidl_session"] = tidl.get_providers()
    res["note"] = ("untrained latency probe: only checks that the compiled batch reproduces the CPU outputs "
                   "numerically; no accuracy meaning; x86 emulation timing says nothing about the C7x")
    write_json(out_dir / name, res)
    print(json.dumps(res))
    return 0


# ------------------------------------------------------------------------------------------ batch-1 check
def _norm_report(r: Dict[str, Any], volatile: Sequence[str]) -> Dict[str, Any]:
    r = json.loads(json.dumps(r))
    r.pop("timings_s", None)
    for a in r.get("artifacts", []):
        if a["path"] in volatile:  # content (and for text/svg debug files, length) varies run to run
            a["sha256"] = a["bytes"] = None
    return r


def _diff_bytes(a: Path, b: Path) -> Optional[int]:
    x, y = a.read_bytes(), b.read_bytes()
    if len(x) != len(y):
        return None
    return int(np.count_nonzero(np.frombuffer(x, np.uint8) != np.frombuffer(y, np.uint8)))


def batch1_check(old: Sequence[Path], new: Path, manifest: Path) -> Dict[str, Any]:
    """Old compile_tidl.py (twice) vs new compile_tidl.py at --batch 1 on the same ONNX and calibration file.

    TIDL itself is not reproducible run to run for some artifact files; those files are found by comparing the
    two OLD runs. Everything else (report keys and values, deterministic artifact files) must be identical."""
    reps = [load_json(d / "compile_report.json") for d in (*old, new)]
    arts = [{a["path"]: a for a in r["artifacts"]} for r in reps]
    names = sorted(set(arts[0]) | set(arts[-1]))
    volatile = sorted(n for n in names if len({(x.get(n) or {}).get("sha256") for x in arts[:-1]}) > 1)
    det = {n: len({(x.get(n) or {}).get("sha256") for x in arts}) == 1 for n in names if n not in volatile}
    norm = [_norm_report(r, volatile) for r in reps]
    man = load_json(manifest)
    files = ((man.get("extra") or {}).get("tidl") or {}).get("files") or {}
    out = {
        "amac": "compile_tidl.py --batch 1 (varsayılan) eski betikle aynı derleme girdisini ve raporu üretir mi",
        "eski_calistirma": len(old),
        "rapor_anahtarlari_ayni": all(set(r) == set(reps[0]) for r in reps),
        "zamanlama_ve_tekrarlanmayan_dosyalar_disinda_rapor_ayni": all(n == norm[0] for n in norm),
        "iki_eski_calistirma_arasinda_degisen_dosyalar": volatile,
        "deterministik_dosyalar_ayni": det,
        "farkli_bayt": {f"{n}: {tag}": _diff_bytes(old[0] / "artifacts" / n, other / "artifacts" / n)
                        for n in volatile if n.endswith(".bin")
                        for tag, other in (("eski1-eski2", old[1]), ("eski1-yeni", new))},
        "manifest_ile_ayni": {n: {f"calistirma_{i + 1}": (x.get(n) or {}).get("sha256") == files.get(n)
                                  for i, x in enumerate(arts)} for n in sorted(files)},
        "boyut_bayt": {n: (arts[-1].get(n) or {}).get("bytes") for n in names},
        "yorum": "TIDL 11_00_06_00 aynı girdiyle iki kez çalıştırıldığında bazı artefakt dosyaları bayt bayt aynı "
                 "çıkmaz; bu dosyalar eski betiğin iki çalıştırmasının karşılaştırmasından bulunur. Yeni betiğin "
                 "batch 1 derleme girdisi (ONNX kopyası, seçenekler, kalibrasyon tensörleri) ayrıca birim "
                 "testleriyle eski davranışa eşit tutulur (tests/test_tidl_scaling.py).",
    }
    out["sonuc"] = bool(out["rapor_anahtarlari_ayni"] and out["zamanlama_ve_tekrarlanmayan_dosyalar_disinda_rapor_ayni"]
                        and all(det.values()))
    return out


# ------------------------------------------------------------------------------------------ bundle
def _failure_record(cdir: Path, vid: str) -> Dict[str, Any]:
    rc_f = cdir / f"{vid}.rc"
    rc = int(rc_f.read_text().strip()) if rc_f.is_file() and rc_f.read_text().strip().lstrip("-").isdigit() else None
    log = cdir / f"{vid}.run.log"
    tail = log.read_text(errors="replace").splitlines()[-15:] if log.is_file() else []
    tail = [re.sub(r"\x1b\[[0-9;]*m", "", t).rstrip() for t in tail]
    return {"rc": rc, "timeout": rc == 124, "log_tail": [t for t in tail if t]}


def compile_summary(v: Dict[str, Any], cdir: Path) -> Dict[str, Any]:
    vid = v["id"]
    rep_f = cdir / vid / "compile_report.json"
    rec = _failure_record(cdir, vid)
    out: Dict[str, Any] = {"id": vid, "rc": rec["rc"]}
    if rep_f.is_file():
        r = load_json(rep_f)
        out.update(success=bool(r.get("success")) and rec["rc"] == 0, subgraphs=r.get("subgraphs"),
                   nodes_delegated=r.get("nodes_delegated"), nodes_total=r.get("nodes_total"),
                   not_delegated=[n["op_type"] for n in r.get("not_delegated_nodes", [])],
                   compile_s=(r.get("timings_s") or {}).get("total_compile"),
                   net_bin_bytes=sum(a["bytes"] for a in r.get("artifacts", [])
                                     if "/" not in a["path"] and a["path"].endswith("_tidl_net.bin")),
                   log_errors=r.get("log_errors", [])[:5])
    else:
        out.update(success=False, subgraphs=None, nodes_delegated=None, nodes_total=None,
                   log_tail=rec["log_tail"], timeout=rec["timeout"])
    out["full_offload"] = bool(out["success"] and out.get("nodes_delegated") == out.get("nodes_total")
                               and out.get("nodes_total"))
    emu_f = cdir / vid / "emulate_report.json"
    if emu_f.is_file():
        e = load_json(emu_f)
        out["emulation"] = {k: e.get(k) for k in ("windows", "calls", "max_abs_diff", "max_abs_diff_rel_to_logit_range",
                                                  "argmax_agreement")}
    elif out["success"]:
        erc = cdir / f"{vid}.emu.rc"
        out["emulation"] = {"durum": "hata", "rc": erc.read_text().strip() if erc.is_file() else None}
    return out


def _add_tar(tf: tarfile.TarFile, name: str, data: Optional[bytes]) -> None:
    ti = tarfile.TarInfo(name)
    ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
    if data is None:
        ti.type, ti.mode = tarfile.DIRTYPE, 0o755
        tf.addfile(ti)
    else:
        ti.size, ti.mode = len(data), 0o644
        tf.addfile(ti, io.BytesIO(data))


def build_bundle(work: Path, bench: Path) -> Dict[str, Any]:
    """Board bundle (reproducible .tar.gz: sorted entries, mtime 0) + the small reports for the repo."""
    grid = load_json(work / "grid.json")
    cdir = work / "compiled"
    files: Dict[str, bytes] = {}
    summaries = []
    for v in grid["variants"]:
        vid = v["id"]
        s = compile_summary(v, cdir)
        summaries.append({**{k: v[k] for k in ("width_mult", "widths", "batch", "macs_per_window", "params")}, **s})
        base = f"{BUNDLE_NAME}/variants/{vid}"
        onnx_bytes = (work / v["onnx"]).read_bytes()
        files[f"{base}/model.onnx"] = onnx_bytes
        tidl_files: Dict[str, str] = {}
        if s["success"]:
            for f in sorted((cdir / vid / "artifacts").iterdir()):
                if f.is_file() and ARTIFACT_RE.match(f.name):
                    data = f.read_bytes()
                    files[f"{base}/artifacts/{f.name}"] = data
                    tidl_files[f.name] = hashlib.sha256(data).hexdigest()
        probe = {"not": PROBE_NOTE, "adr": "docs/adr/0025-tidl-scaling.md", "id": vid, "width_mult": v["width_mult"],
                 "widths": v["widths"], "kernels": v["kernels"], "batch": v["batch"], "seed": v["seed"],
                 "macs_per_window": v["macs_per_window"], "params": v["params"], "onnx_file": "model.onnx",
                 "onnx_sha256": hashlib.sha256(onnx_bytes).hexdigest(), "input_name": INPUT_NAME,
                 "input_shape": v["input_shape"], "tidl_artifacts_dir": "artifacts", "tidl_files": tidl_files,
                 "compile": {k: s.get(k) for k in ("success", "full_offload", "subgraphs", "nodes_delegated",
                                                   "nodes_total", "rc")}}
        files[f"{base}/probe.json"] = (json.dumps(probe, ensure_ascii=False, indent=1) + "\n").encode()
        # repo copies of the compile evidence (container paths only, no host path)
        dst = bench / "derleme" / vid
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("compile_report.json", "emulate_report.json"):
            if (cdir / vid / name).is_file():
                (dst / name).write_bytes((cdir / vid / name).read_bytes())
        if not s["success"]:
            write_json(dst / "derleme_hatasi.json", _failure_record(cdir, vid))
    bdir = work / "bundle"
    bdir.mkdir(parents=True, exist_ok=True)
    tgz = bdir / f"{BUNDLE_NAME}.tar.gz"
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        dirs = sorted({str(Path(n).parent) for n in files} | {BUNDLE_NAME, f"{BUNDLE_NAME}/variants"})
        expanded = set()
        for d in dirs:
            p = Path(d)
            while str(p) not in (".", ""):
                expanded.add(str(p))
                p = p.parent
        for d in sorted(expanded):
            _add_tar(tf, d, None)
        for n in sorted(files):
            _add_tar(tf, n, files[n])
    with open(tgz, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0, compresslevel=9) as gz:
        gz.write(raw.getvalue())
    manifest = {
        "adr": "docs/adr/0025-tidl-scaling.md", "paket": tgz.name, "paket_sha256": sha256_file(tgz),
        "paket_bayt": tgz.stat().st_size, "acilmis_bayt": sum(len(b) for b in files.values()),
        "kaynak": f"~/code/tiny-aero-data/tidl_out/scaling/bundle/{tgz.name}",
        "aktarma": "scp ile kartın ev dizinine; scripts/tidl_scaling_session.sh SHA256'yı bu dosyaya göre denetler",
        "varyantlar": [v["id"] for v in grid["variants"]],
        "dosyalar": {n[len(BUNDLE_NAME) + 1:]: hashlib.sha256(b).hexdigest() for n, b in sorted(files.items())},
    }
    write_json(bench / "bundle_manifest.json", manifest)
    g = {k: v for k, v in grid.items() if k != "variants"}
    g["variants"] = [{k: v[k] for k in v if k != "onnx"} for v in grid["variants"]]
    write_json(bench / "grid.json", g)
    cr = load_json(work / "compile_run.json") if (work / "compile_run.json").is_file() else {}
    write_json(bench / "derleme_ozeti.json", {"adr": "docs/adr/0025-tidl-scaling.md", "derleme": cr,
                                              "varyantlar": summaries})
    (bench / "derleme_ozeti.md").write_text(compile_table(summaries), encoding="utf-8")
    return manifest


def compile_table(rows: Sequence[Dict[str, Any]]) -> str:
    def f(x, nd=0):
        return "-" if not isinstance(x, (int, float)) else (f"{x:.{nd}f}" if nd else f"{x}")

    out = ["| Sonda | Genişlik | Batch | MAC/pencere | Parametre | Derleme | Alt-graf | C7x düğüm | net.bin (bayt) | "
           "Emülasyon maks. fark / aralık | Emülasyon argmax uyumu |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ok = "tamam" if r.get("success") else f"BAŞARISIZ (kod {r.get('rc')})"
        nodes = f"{r.get('nodes_delegated')}/{r.get('nodes_total')}" if r.get("nodes_total") else "-"
        emu = (r.get("emulation") or {}).get("max_abs_diff_rel_to_logit_range")
        agree = (r.get("emulation") or {}).get("argmax_agreement")
        out.append(f"| {r['id']} | {'-'.join(str(w) for w in r['widths'])} | {r['batch']} | {r['macs_per_window']} | "
                   f"{r['params']} | {ok} | {f(r.get('subgraphs'))} | {nodes} | {f(r.get('net_bin_bytes'))} | "
                   f"{f(emu, 4)} | {f(agree, 3)} |")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------ report (board-safe)
def _cond(v: Dict[str, Any], backend: str, cond: str) -> Dict[str, Any]:
    return ((v.get("pencere_basina") or {}).get(backend) or {}).get(cond) or {}


def report_rows(perf: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for v in perf.get("varyantlar", []):
        comp = v.get("derleme") or {}
        full = bool(comp.get("success")) and comp.get("nodes_delegated") == comp.get("nodes_total") \
            and bool(comp.get("nodes_total"))
        r: Dict[str, Any] = {"id": v.get("id"), "tur": v.get("tur"), "width_mult": v.get("width_mult"),
                             "batch": v.get("batch"), "macs_per_window": v.get("macs_per_window"),
                             "tam_devredildi": full,
                             "durum": {b: (x or {}).get("durum") for b, x in (v.get("arka_uclar") or {}).items()}}
        for cond in ("bosta", "yuk_altinda"):
            t, c = _cond(v, "tidl", cond), _cond(v, "cpu", cond)
            r[cond] = {"tidl_p50_ms_pencere": t.get("p50_ms"), "cpu_p50_ms_pencere": c.get("p50_ms"),
                       "tidl_p99_ms_pencere": t.get("p99_ms"), "cpu_p99_ms_pencere": c.get("p99_ms"),
                       "tidl_cpu_ms_pencere": t.get("process_cpu_ms"), "cpu_cpu_ms_pencere": c.get("process_cpu_ms")}
            r[cond]["oran_p50"] = (t["p50_ms"] / c["p50_ms"]) if t.get("p50_ms") and c.get("p50_ms") else None
            r[cond]["oran_p99"] = (t["p99_ms"] / c["p99_ms"]) if t.get("p99_ms") and c.get("p99_ms") else None
            r[cond]["oran_islemci"] = ((t["process_cpu_ms"] / c["process_cpu_ms"])
                                       if t.get("process_cpu_ms") and c.get("process_cpu_ms") else None)
        chk = ((v.get("arka_uclar") or {}).get("tidl") or {}).get("cikti_denetimi")
        if isinstance(chk, dict):  # informational only: never read by crossover()
            r["cikti_denetimi"] = ({k: chk.get(k) for k in CHECK_KEYS} if "durum" not in chk
                                   else {"durum": chk.get("durum"), "neden": chk.get("neden")})
        rows.append(r)
    return rows


CHECK_KEYS = ("max_abs_diff", "max_abs_diff_rel_to_logit_range", "argmax_agreement", "slot_shift_max_abs_diff")


def crossover(rows: Sequence[Dict[str, Any]], cond: str = "bosta") -> Dict[str, Any]:
    """ADR-0025 rule. Wins only among fully delegated probes with both backends measured."""
    elig = [r for r in rows if r.get("tur") == "sonda" and r.get("tam_devredildi")
            and r[cond]["tidl_p50_ms_pencere"] is not None and r[cond]["cpu_p50_ms_pencere"] is not None]
    win = {r["id"]: r[cond]["tidl_p50_ms_pencere"] < r[cond]["cpu_p50_ms_pencere"] for r in elig}
    b1 = sorted((r for r in elig if r["batch"] == 1), key=lambda r: (r["macs_per_window"], r["id"]))
    mac_x = next((r for r in b1 if win[r["id"]]), None)
    batch_x: Dict[str, Any] = {}
    for m in sorted({r["width_mult"] for r in elig}):
        series = sorted((r for r in elig if r["width_mult"] == m), key=lambda r: r["batch"])
        hit = next((r for r in series if win[r["id"]]), None)
        batch_x[f"x{m}"] = hit["batch"] if hit else None
    # every row that is not the anchor model and not eligible, including a broken probe folder (no 'tur')
    excluded = [r["id"] for r in rows if r.get("tur") != "model" and r["id"] not in win]
    out = {"kosul": cond, "uygun_sonda": len(elig), "toplam_sonda": sum(1 for r in rows if r.get("tur") != "model"),
           "kazanan": sorted(i for i, w in win.items() if w), "kaybeden": sorted(i for i, w in win.items() if not w),
           "disarida_kalan": excluded,
           "mac_kesisimi_batch1": ({"id": mac_x["id"], "macs_per_window": mac_x["macs_per_window"]} if mac_x else None),
           "batch_kesisimi": batch_x}
    if not elig:
        out["sonuc"] = "ölçüm yok (TIDL ölçülmedi ya da tam devredilmiş sonda yok): kesişim değerlendirilemez"
    elif any(win.values()):
        out["sonuc"] = "kesişim var"
    else:
        out["sonuc"] = "bu ızgarada kesişim yok"
    return out


def plot(rows: Sequence[Dict[str, Any]], path: Path) -> Optional[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return "matplotlib yok: grafik atlandı"
    pts = [r for r in rows if r.get("tur") == "sonda" and r["bosta"]["oran_p50"] is not None]
    if not pts:
        return "TIDL/CPU oranı yok: grafik atlandı"
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for b in sorted({r["batch"] for r in pts}):
        s = sorted((r for r in pts if r["batch"] == b), key=lambda r: r["macs_per_window"])
        ax[0].plot([r["macs_per_window"] / 1e6 for r in s], [r["bosta"]["oran_p50"] for r in s], "o-", label=f"batch {b}")
    for m in sorted({r["width_mult"] for r in pts}):
        s = sorted((r for r in pts if r["width_mult"] == m), key=lambda r: r["batch"])
        ax[1].plot([r["batch"] for r in s], [r["bosta"]["oran_p50"] for r in s], "o-", label=f"genişlik x{m}")
    for a, xl in zip(ax, ("MMAC / pencere", "statik batch")):
        a.axhline(1.0, color="k", lw=0.8, ls="--")
        a.set_xscale("log", base=2 if xl == "statik batch" else 10)
        a.set_xlabel(xl)
        a.set_ylabel("TIDL / CPU, p50 pencere başına (boşta)")
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    fig.suptitle("ADR-0025: 1'in altı = TIDL pencere başına daha hızlı")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return None


def write_report(perf_path: Path, out_dir: Path, make_plot: bool = True) -> Dict[str, Any]:
    perf = load_json(perf_path)
    rows = report_rows(perf)
    res = {"adr": "docs/adr/0025-tidl-scaling.md", "kaynak": perf_path.name,
           "o1_tidl_olcumu": bool(perf.get("o1_tidl_olcumu")), "kuru_calistirma": (perf.get("ortam") or {}).get("kuru_calistirma"),
           "ortam": perf.get("ortam"), "ayarlar": perf.get("ayarlar"), "olcum_suresi_s": perf.get("sure_s"),
           "satirlar": rows, "kesisim": {"birincil_bosta": crossover(rows, "bosta"),
                                        "ikincil_yuk_altinda": crossover(rows, "yuk_altinda")}}
    if not res["o1_tidl_olcumu"]:
        res["uyari"] = "O1 TIDL ölçümü değil (kuru çalıştırma ya da TIDL yok): kesişim iddiası yapılmaz"
    out_dir.mkdir(parents=True, exist_ok=True)
    if make_plot:
        note = plot(rows, out_dir / "oran_grafigi.png")
        res["grafik"] = note or "oran_grafigi.png"
    write_json(out_dir / "olcekleme_ozeti.json", res)
    (out_dir / "OZET.md").write_text(report_markdown(res), encoding="utf-8")
    return res


def report_markdown(res: Dict[str, Any]) -> str:
    def f(x, nd=4):
        return "-" if not isinstance(x, (int, float)) else f"{x:.{nd}f}"

    lines = ["# TIDL ↔ CPU ölçekleme (ADR-0025)", ""]
    if res.get("uyari"):
        lines += [f"**{res['uyari']}**", ""]
    lines += [f"Kaynak: `{res['kaynak']}`; ölçüm süresi {f(res.get('olcum_suresi_s'), 1)} s. Sondalar eğitilmemiştir; "
              "doğruluk iddiası yoktur. Pencere başına = çağrı değeri / batch.", "",
              "| Varyant | Batch | MAC/pencere | Tam devir | Koşul | TIDL p50/pencere (ms) | CPU p50/pencere (ms) | "
              "TIDL/CPU p50 | TIDL p99/pencere | CPU p99/pencere | süreç CPU/pencere TIDL | CPU |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["satirlar"]:
        for cond, lab in (("bosta", "boşta"), ("yuk_altinda", "yük altında")):
            c = r[cond]
            lines.append(f"| {r['id']} | {r['batch']} | {r['macs_per_window']} | {'evet' if r['tam_devredildi'] else 'hayır'} | "
                         f"{lab} | {f(c['tidl_p50_ms_pencere'])} | {f(c['cpu_p50_ms_pencere'])} | {f(c['oran_p50'], 3)} | "
                         f"{f(c['tidl_p99_ms_pencere'])} | {f(c['cpu_p99_ms_pencere'])} | {f(c['tidl_cpu_ms_pencere'])} | "
                         f"{f(c['cpu_cpu_ms_pencere'])} |")
    for key, lab in (("birincil_bosta", "Birincil (boşta)"), ("ikincil_yuk_altinda", "İkincil (yük altında)")):
        k = res["kesisim"][key]
        lines += ["", f"**{lab}: {k['sonuc']}** (uygun sonda {k['uygun_sonda']}/{k['toplam_sonda']}). MAC kesişimi "
                  f"(batch 1): {k['mac_kesisimi_batch1']}; batch kesişimi: {k['batch_kesisimi']}; kazanan: "
                  f"{k['kazanan']}; kaybeden: {k['kaybeden']}; dışarıda kalan: {k['disarida_kalan']}."]
    chk = [r for r in res["satirlar"] if r.get("cikti_denetimi")]
    if chk:
        lines += ["", "TIDL ↔ CPU çıktı denetimi (tek çağrı, sabit girdi; bilgi amaçlı, ön kayıttan sonra eklendi, "
                  "kesişim kararına girmez). Slot kaydırma farkı: aynı pencere batch içinde bir sıra kaydırılınca "
                  "TIDL çıktısının en büyük değişimi (batch 1'de yok).", "",
                  "| Varyant | Batch | maks. fark | maks. fark / CPU logit aralığı | argmax uyumu | slot kaydırma farkı |",
                  "|---|---|---|---|---|---|"]
        for r in chk:
            c = r["cikti_denetimi"]
            if "durum" in c:
                lines.append(f"| {r['id']} | {r['batch']} | {c['durum']}: {c.get('neden')} | | | |")
            else:
                lines.append(f"| {r['id']} | {r['batch']} | {f(c['max_abs_diff'])} | "
                             f"{f(c['max_abs_diff_rel_to_logit_range'], 3)} | {f(c['argmax_agreement'], 3)} | "
                             f"{f(c.get('slot_shift_max_abs_diff'))} |")
    if res.get("grafik"):
        lines += ["", f"Grafik: {res['grafik']}"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------ CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export")
    p.add_argument("--work", type=Path, default=DEFAULT_WORK)
    p.add_argument("--mults", default=",".join(map(str, WIDTH_MULTS)))
    p.add_argument("--batches", default=",".join(map(str, BATCHES)))
    p = sub.add_parser("compile")
    p.add_argument("--work", type=Path, default=DEFAULT_WORK)
    p.add_argument("--host", default=os.environ.get("TIDL_HOST"), help="ssh alias of the x86 Docker host (TIDL_HOST)")
    p.add_argument("--calib", type=Path, required=True, help="train-split calibration windows [N,6,1,128]")
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--only", default="", help="comma list of variant ids")
    p.add_argument("--timeout", type=int, default=1800, help="per-compile limit in the container (s)")
    p = sub.add_parser("emulate")
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--name", default="emulate_report.json", help="report file name inside --dir")
    p = sub.add_parser("batch1-check")
    p.add_argument("--old", type=Path, action="append", required=True, help="old-script compile dir (give two)")
    p.add_argument("--new", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=ROOT / "model" / "manifest.json")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("bundle")
    p.add_argument("--work", type=Path, default=DEFAULT_WORK)
    p.add_argument("--bench", type=Path, default=BENCH)
    p = sub.add_parser("report")
    p.add_argument("--perf", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "export":
        export_grid(a.work, [int(x) for x in a.mults.split(",")], [int(x) for x in a.batches.split(",")])
    elif a.cmd == "compile":
        if not a.host:
            print("HATA: --host ya da TIDL_HOST gerekli", file=sys.stderr)
            return 2
        return compile_remote(a.work, a.host, a.calib, a.frames, [x for x in a.only.split(",") if x], a.timeout)
    elif a.cmd == "emulate":
        return emulate(a.dir, a.inputs, a.name)
    elif a.cmd == "batch1-check":
        if len(a.old) != 2:
            print("HATA: --old iki kez verilmeli", file=sys.stderr)
            return 2
        res = batch1_check(a.old, a.new, a.manifest)
        write_json(a.out, res)
        print(json.dumps({"sonuc": res["sonuc"], "degisen": res["iki_eski_calistirma_arasinda_degisen_dosyalar"]}))
        return 0 if res["sonuc"] else 1
    elif a.cmd == "bundle":
        m = build_bundle(a.work, a.bench)
        print(json.dumps({k: m[k] for k in ("paket", "paket_sha256", "paket_bayt", "acilmis_bayt")}))
    elif a.cmd == "report":
        res = write_report(a.perf, a.out, not a.no_plot)
        print(json.dumps(res["kesisim"]["birincil_bosta"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
