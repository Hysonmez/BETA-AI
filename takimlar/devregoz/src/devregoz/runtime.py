"""ONNX Runtime session on TIDL (C7x/MMA) or CPU only.

On the board the TIDL provider exists only after `source /opt/t3-edgeai-env` in the SAME process
environment. `sudo python3` strips LD_LIBRARY_PATH, so run as root via `sudo su` (or the
evaluation runner, which loads the file itself) and let this module fail loudly otherwise.
A provider listed first is not proof of offload: offload evidence comes from TI benchmark
counters (`get_TI_benchmark_data`) and compiled subgraphs (see scripts/probe_model.py).
"""
from __future__ import annotations

import gc
import time
from typing import Dict, List, Optional

import numpy as np

from . import log
from .manifest import Manifest, tidl_net_header

TIDL = "TIDLExecutionProvider"


class InferenceError(RuntimeError):
    """Model/runtime/environment failure (CLI exit code 3)."""


def _ort():
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise InferenceError("onnxruntime import failed; is /opt/t3-edgeai-env loaded in this process?") from e
    return ort


def environment() -> Dict[str, object]:
    ort = _ort()
    return {"ort_version": ort.__version__, "available_providers": list(ort.get_available_providers())}


def ti_stats(sess) -> Optional[Dict[str, float]]:
    """Per-run TI counters in ms, or None when the runtime does not expose them (CPU/standard ORT)."""
    getter = getattr(sess, "get_TI_benchmark_data", None)
    if getter is None:
        return None
    data = getter()
    ids = sorted({k.split("ts:subgraph_")[1].split("_proc_start")[0]
                  for k in data if k.startswith("ts:subgraph_") and k.endswith("_proc_start")})
    if not ids:
        return {"subgraphs": 0.0}
    proc = sum(data[f"ts:subgraph_{i}_proc_end"] - data[f"ts:subgraph_{i}_proc_start"] for i in ids)
    copy = sum((data[f"ts:subgraph_{i}_copy_in_end"] - data[f"ts:subgraph_{i}_copy_in_start"])
               + (data[f"ts:subgraph_{i}_copy_out_end"] - data[f"ts:subgraph_{i}_copy_out_start"]) for i in ids)
    total = data["ts:run_end"] - data["ts:run_start"]
    return {"subgraphs": float(len(ids)), "proc_ms": proc / 1e6, "copy_ms": copy / 1e6, "total_ms": total / 1e6}


class Runtime:
    def __init__(self, m: Manifest, mode: str = "tidl"):
        """mode: 'tidl' (C7x with CPU fallback layers) or 'cpu' (comparison only, B04/U05)."""
        if mode not in ("tidl", "cpu"):
            raise ValueError(f"unknown runtime mode {mode!r}")
        ort = _ort()
        if not m.onnx.is_file():
            raise InferenceError(f"model missing: {m.onnx}")
        so = ort.SessionOptions()
        so.log_severity_level = 3
        providers: List = ["CPUExecutionProvider"]
        self.net_header: Optional[str] = None
        if mode == "tidl":
            available = ort.get_available_providers()
            if TIDL not in available:
                raise InferenceError(f"{TIDL} not available {available}; use `sudo su` then "
                                     "`source /opt/t3-edgeai-env` (plain `sudo python3` drops the environment)")
            nets = sorted(m.artifacts.glob("*_tidl_net.bin")) if m.artifacts.is_dir() else []
            if not nets:
                raise InferenceError(f"no compiled TIDL subgraph in {m.artifacts}")
            self.net_header = tidl_net_header(nets[0])
            if m.net_header and self.net_header != m.net_header:
                raise InferenceError(f"TIDL net header {self.net_header} != manifest {m.net_header}")
            opts = {"artifacts_folder": str(m.artifacts), "core_number": m.tidl_core, "debug_level": 0}
            providers = [(TIDL, opts), "CPUExecutionProvider"]
        t0 = time.perf_counter_ns()
        try:
            self.sess = ort.InferenceSession(str(m.onnx), providers=providers, sess_options=so)
        except Exception as e:  # noqa: BLE001  ORT raises several unrelated types
            raise InferenceError(f"session open failed: {e}") from e
        self.mode = mode
        self.active = list(self.sess.get_providers())
        inputs = self.sess.get_inputs()
        if len(inputs) != 1:
            raise InferenceError(f"expected one model input, got {len(inputs)}")
        self.input = inputs[0]
        if m.input_name and self.input.name != m.input_name:
            raise InferenceError(f"input name {self.input.name} != manifest {m.input_name}")
        want_type = "tensor(float)" if m.dtype == "float32" else "tensor(uint8)"
        if self.input.type != want_type:
            raise InferenceError(f"input type {self.input.type} != manifest {want_type}")
        shape = list(self.input.shape)
        if shape[1:] != [3, m.input_size_px, m.input_size_px]:
            raise InferenceError(f"input shape {shape} != [1,3,{m.input_size_px},{m.input_size_px}]")
        self.output_names = [o.name for o in self.sess.get_outputs()]
        if m.output_format == "ti_dets_labels" and self.output_names[:2] != ["dets", "labels"]:
            raise InferenceError(f"outputs {self.output_names} do not start with dets, labels")
        if mode == "tidl" and self.active[0] != TIDL:
            raise InferenceError(f"TIDL requested but active providers are {self.active}")
        log.info("runtime", "session_open", mode=mode, providers=",".join(self.active),
                 input=f"{self.input.name}:{shape}:{self.input.type}", outputs=",".join(self.output_names),
                 net_header=self.net_header, open_ms=round((time.perf_counter_ns() - t0) / 1e6, 1))

    @property
    def tidl_active(self) -> bool:
        return bool(self.active) and self.active[0] == TIDL

    def run(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        try:
            values = self.sess.run(self.output_names, {self.input.name: x})
        except Exception as e:  # noqa: BLE001
            raise InferenceError(f"inference failed: {e}") from e
        return dict(zip(self.output_names, values, strict=False))

    def stats(self) -> Optional[Dict[str, float]]:
        return ti_stats(self.sess) if self.tidl_active else None

    def close(self) -> None:
        """Release the session so TIOVX shared memory is freed before the process exits."""
        self.sess = None
        gc.collect()
