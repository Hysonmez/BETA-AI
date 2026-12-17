"""ONNX Runtime session handling: TIDL first, CPU fallback (docs/02, docs/05).

Board rules:
  * onnxruntime comes from the system (TI's t3-onnxruntime); never pip-installed.
  * one TIDL session per process; always release it (DDR_SHARED_MEM leaks otherwise).
  * run manual tests as root after `source /opt/t3-edgeai-env` (sudo python3 strips the env -> silent CPU).
"""
from __future__ import annotations

import gc
import os
import tarfile
from pathlib import Path

import numpy as np

TIDL = "TIDLExecutionProvider"
CPU = "CPUExecutionProvider"


def ort_yukle():
    import onnxruntime as ort  # system package on the board
    return ort


def ortam_bilgisi() -> dict:
    """Facts to log at start (which onnxruntime is used and what it can do)."""
    try:
        ort = ort_yukle()
        return {"ort_dosya": getattr(ort, "__file__", "?"), "ort_surum": getattr(ort, "__version__", "?"),
                "saglayicilar": list(ort.get_available_providers())}
    except Exception as hata:  # noqa: BLE001
        return {"ort_hata": f"{type(hata).__name__}: {hata}"}


def artifacts_ac(tarball: Path, hedef: Path) -> Path:
    """Safely extract the TIDL artifacts tarball (no absolute paths, no '..', no links).
    A previous extraction made by this function is replaced (never pair new model.onnx with stale artifacts)."""
    import shutil
    isaret = ".kulaknobet_cikarim"
    if hedef.exists():
        if (hedef / isaret).is_file():
            shutil.rmtree(hedef)
        elif any(hedef.iterdir()):
            raise ValueError(f"{hedef} exists and was not created by artifacts_ac; refusing to extract into it")
    hedef.mkdir(parents=True, exist_ok=True)
    (hedef / isaret).write_text(str(tarball) + "\n", encoding="utf-8")
    kok = hedef.resolve()
    with tarfile.open(tarball, "r:*") as tar:
        uyeler = []
        for u in tar.getmembers():
            yol = (kok / u.name).resolve()
            if not (u.isfile() or u.isdir()) or (yol != kok and kok not in yol.parents):
                raise ValueError(f"unsafe member in {tarball.name}: {u.name}")
            uyeler.append(u)
        tar.extractall(kok, members=uyeler)
    # the tarball holds one top folder (e.g. kulaknobet_int8/) or the files directly
    icerik = [p for p in kok.iterdir() if p.name != isaret]
    if len(icerik) == 1 and icerik[0].is_dir():
        return icerik[0]
    return kok


class Cikarici:
    """Wraps one InferenceSession. Call with a (1,1,96,64) float32 array -> logits (2,)."""

    def __init__(self, onnx_yolu: str | Path, artifacts: str | Path | None = None, tidl: bool = True,
                 cekirdek: int = 1, log=print, cpu_thread: int = 0):
        self.log = log
        self.sess = None
        self.saglayici = None
        self.tidl_aktif = 0
        ort = ort_yukle()
        mevcut = ort.get_available_providers()
        onnx_yolu = str(onnx_yolu)
        if tidl and TIDL in mevcut and artifacts and Path(artifacts).is_dir():
            # 'core_number' selects the C7x core (option name to be confirmed against TI's examples at tag
            # 11_00_06_00 and on the board). If a build rejects it, retry without it.
            denemeler = [{"artifacts_folder": str(artifacts), "core_number": int(cekirdek)},
                         {"artifacts_folder": str(artifacts)}]
            for secenek in denemeler:
                try:
                    so = ort.SessionOptions()
                    self.sess = ort.InferenceSession(onnx_yolu, sess_options=so, providers=[TIDL, CPU],
                                                     provider_options=[secenek, {}])
                    if self.sess.get_providers()[0] != TIDL:
                        raise RuntimeError(f"TIDL not first provider: {self.sess.get_providers()}")
                    self.saglayici, self.tidl_aktif = TIDL, 1
                    self.log(f"[cikarim] TIDL session OK, options={secenek}")
                    break
                except Exception as hata:  # noqa: BLE001
                    self.log(f"[cikarim] TIDL session failed with {secenek}: {type(hata).__name__}: {hata}")
                    self.sess = None
                    gc.collect()
        elif tidl:
            neden = ("TIDLExecutionProvider not available" if TIDL not in mevcut
                     else f"artifacts folder missing: {artifacts}")
            self.log(f"[cikarim] {neden}")
        if self.sess is None:
            so = ort.SessionOptions()
            if cpu_thread:
                so.intra_op_num_threads = int(cpu_thread)
            self.sess = ort.InferenceSession(onnx_yolu, sess_options=so, providers=[CPU])
            self.saglayici, self.tidl_aktif = CPU, 0
            if tidl:
                self.log("!" * 70 + "\n[cikarim] WARNING: running on CPU, NOT on the C7x accelerator\n" + "!" * 70)
        self.giris = self.sess.get_inputs()[0].name
        try:
            self.meta = dict(self.sess.get_modelmeta().custom_metadata_map)
        except Exception:  # noqa: BLE001
            self.meta = {}

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(1, 1, 96, 64)
        return np.asarray(self.sess.run(None, {self.giris: x})[0], dtype=np.float32).reshape(-1)

    def kapat(self) -> None:
        self.sess = None
        gc.collect()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.kapat()


def thread_sinirla(n: int = 2) -> None:
    """Limit BLAS/OpenMP threads for NumPy feature code (set before importing numpy where possible)."""
    for ad in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(ad, str(n))
