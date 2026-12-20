"""Patch-feature extraction with the student network on the C7x/MMA accelerator (or on CPU)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .config import Config


def tidl_artifacts_ok(artifacts_dir) -> bool:
    d = Path(artifacts_dir)
    return d.is_dir() and any(d.glob("subgraph_*_tidl_net.bin"))


def preprocess(bgr, cfg: Config) -> np.ndarray:
    """BGR uint8 image -> normalized (1, 3, S, S) float32 RGB tensor.

    Whole frame resized with INTER_LINEAR (INTER_AREA took 23 ms for 640x480 on the O1; this
    whole function takes ~9 ms). Training, calibration and the board must all call this.
    """
    s = cfg.input_size
    if bgr.shape[:2] != (s, s):
        bgr = cv2.resize(bgr, (s, s), interpolation=cv2.INTER_LINEAR)
    mean = tuple(255.0 * float(m) for m in cfg.mean)
    blob = cv2.dnn.blobFromImage(bgr, 1.0, None, mean, swapRB=True, crop=False)
    blob[0] *= (1.0 / (255.0 * np.asarray(cfg.std, np.float32)))[:, None, None]
    return blob


class FeatureExtractor:
    """Runs the student network; returns one embedding per patch of the output map."""

    def __init__(self, model_dir, mode="auto", core_number=1, debug_level=0):
        import onnxruntime as ort

        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
        self.cfg = Config.from_model_json(model_dir / "model.json")
        self.onnx_path = model_dir / meta.get("onnx", "student.onnx")
        self.artifacts = model_dir / meta.get("artifacts", "artifacts")
        self.version = meta.get("version", "")

        available = ort.get_available_providers()
        can_tidl = "TIDLExecutionProvider" in available and tidl_artifacts_ok(self.artifacts)
        if mode == "auto":
            mode = "tidl" if can_tidl else "cpu"
        if mode == "tidl" and not can_tidl:
            raise RuntimeError(
                f"TIDL requested but unavailable (providers={available}, artifacts={self.artifacts})")
        if mode not in ("tidl", "cpu"):
            raise ValueError(f"unknown mode {mode!r}")
        self.mode = mode

        so = ort.SessionOptions()
        so.log_severity_level = 3
        if mode == "tidl":
            opts = {
                "artifacts_folder": str(self.artifacts),
                "debug_level": int(debug_level),
                "core_number": int(core_number),   # 1-indexed
            }
            self.session = ort.InferenceSession(
                str(self.onnx_path), sess_options=so,
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[opts, {}],
            )
        else:
            self.session = ort.InferenceSession(
                str(self.onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        self.last_net_ms = None

    def preprocess(self, bgr) -> np.ndarray:
        return preprocess(bgr, self.cfg)

    def run(self, x) -> np.ndarray:
        """Runs the network on a preprocessed tensor; returns its raw (1, D, H, W) output."""
        t0 = time.perf_counter()
        out = self.session.run(None, {self.input_name: x})[0]
        self.last_net_ms = (time.perf_counter() - t0) * 1000.0
        return out

    def extract(self, bgr) -> np.ndarray:
        """Returns patch features with shape (map_size*map_size, emb_dim), float32."""
        out = self.run(self.preprocess(bgr))
        d, h, w = out.shape[1:]
        if (d, h, w) != (self.cfg.emb_dim, self.cfg.map_size, self.cfg.map_size):
            raise RuntimeError(f"network output {out.shape} does not match model.json")
        return np.ascontiguousarray(out.reshape(d, h * w).T, dtype=np.float32)

    def accelerator_ms(self):
        """C7x processing time of the last run, if the runtime exposes it; else None."""
        get = getattr(self.session, "get_TI_benchmark_data", None)
        if self.mode != "tidl" or get is None:
            return None
        try:
            stats = get()
            total = 0
            found = False
            for key, start in stats.items():
                if key.startswith("ts:subgraph_") and key.endswith("_proc_start"):
                    end = stats.get(key[:-len("_proc_start")] + "_proc_end")
                    if end is not None:
                        total += end - start
                        found = True
            return total / 1e6 if found else None   # timestamps are in ns
        except Exception:
            return None
