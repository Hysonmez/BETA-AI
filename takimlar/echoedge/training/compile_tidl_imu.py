"""x86-64 Ubuntu üzerinde edgeai-tidl-tools (AM67A / SDK 11_00_00) ile IMU INT8 TIDL derleme betiği.

Not: Texas Instruments TIDL derlemesi hedef T3-GEM-O1 kartında değil,
x86-64 host bilgisayarda (edgeai-tidl-tools AM67A ortamında) çalıştırılır:
  export TIDL_TOOLS_PATH=/path/to/edgeai-tidl-tools/tools/AM67A/tidl_tools
  export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:${LD_LIBRARY_PATH:-}
  python3 training/compile_tidl_imu.py
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort

RUNTIME_DOSYALARI = (
    "allowedNode.txt",
    "onnxrtMetaData.txt",
    "subgraph_0_tidl_io_1.bin",
    "subgraph_0_tidl_net.bin",
)


def _tidl_tools_bul() -> str:
    env_p = os.environ.get("TIDL_TOOLS_PATH", "").strip()
    if env_p and Path(env_p).is_dir():
        return env_p
    for pat in (
        os.path.expanduser("~/ti_derleme/edgeai-tidl-tools/tools/AM67A/tidl_tools"),
        os.path.expanduser("~/ti_derleme/*/*tidl_tools*"),
        os.path.expanduser("~/*tidl_tools*"),
    ):
        for cand in sorted(glob.glob(pat)):
            if "AM67A" in cand and Path(cand).is_dir():
                return cand
    return env_p


def _sekil_bilgisi_ekle(model_path: Path) -> None:
    """ONNX modelinde value_info eksikse shape inference çalıştırıp kaydeder (19/19 C7x offload)."""
    try:
        import onnx
        from onnx import shape_inference
    except ImportError:
        return

    model = onnx.load(str(model_path))
    if len(model.graph.value_info) == 0:
        inferred = shape_inference.infer_shapes(model)
        onnx.save(inferred, str(model_path))
        print(f"[IMU-TIDL] Eksik value_info eklendi ({len(inferred.graph.value_info)} tensör) -> {model_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX -> TI AM67A TIDL INT8 Derleme (IMU)")
    parser.add_argument("--model", default="model/imu/seismic_net.onnx")
    parser.add_argument("--calib-data", default="model/imu/calibration_data.npy")
    parser.add_argument("--out-dir", default="model/imu/tidl_artifacts")
    parser.add_argument("--num-calib-frames", type=int, default=100)
    args = parser.parse_args()

    available = ort.get_available_providers()
    if "TIDLCompilationProvider" not in available and "TIDLExecutionProvider" not in available:
        raise RuntimeError(
            "Bu Python ortamında TI edgeai-tidl-tools kurulu değil. "
            "Lütfen x86-64 Ubuntu üzerinde TI Processor SDK 11_00_00 uyumlu "
            "edgeai-tidl-tools (AM67A) ortamında çalıştırın. Mevcut provider'lar: "
            f"{available}"
        )

    tidl_tools_path = _tidl_tools_bul()
    if not tidl_tools_path:
        raise RuntimeError("TIDL_TOOLS_PATH ayarlı değil ve AM67A tidl_tools klasörü bulunamadı.")

    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(f"IMU ONNX modeli bulunamadı: {model_path}")
    _sekil_bilgisi_ekle(model_path)

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    calib = np.load(args.calib_data).astype(np.float32)
    n_frames = min(args.num_calib_frames, calib.shape[0])

    compile_options = {
        "tidl_tools_path": tidl_tools_path,
        "artifacts_folder": str(out_dir.resolve()),
        "tensor_bits": 8,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": n_frames,
        "advanced_options:calibration_iterations": 5,
        "debug_level": 1,
    }

    provider_name = "TIDLCompilationProvider" if "TIDLCompilationProvider" in available else "TIDLExecutionProvider"
    sess_opts = ort.SessionOptions()
    sess = ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=[(provider_name, compile_options), "CPUExecutionProvider"],
    )
    input_name = sess.get_inputs()[0].name

    for i in range(n_frames):
        sess.run(None, {input_name: calib[i : i + 1]})
    del sess

    # Kartta yalnızca gerekli 4 çalışma dosyasını bırak
    temp_dir = out_dir / "tempDir"
    if temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)

    eksik = [ad for ad in RUNTIME_DOSYALARI if not (out_dir / ad).is_file()]
    if eksik:
        raise RuntimeError(f"Derleme tamamlandı ancak beklenen TIDL dosyaları eksik: {eksik} ({out_dir})")

    print(f"[TIDL DERLEME TAMAM] 4 çalışma dosyası doğrulandı -> {out_dir.resolve()}")


if __name__ == "__main__":
    main()
