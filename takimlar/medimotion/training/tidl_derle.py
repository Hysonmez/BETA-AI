"""TI EdgeAI TIDL Tools x86 Linux ortamında AM67A için INT8 derlemesi."""
import argparse
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort

from sentetik import road_patch


def compile_model(destination):
    if os.environ.get("SOC", "").lower() not in ("am67a", "j722s"):
        raise RuntimeError("AM67A için SOC=am67a ile TI ortamını yükleyin.")
    if "TIDLCompilationProvider" not in ort.get_available_providers():
        raise RuntimeError("TI derleme sağlayıcısı bulunamadı.")
    tools = Path(os.environ["TIDL_TOOLS_PATH"])
    if not tools.is_dir() or destination.exists():
        raise ValueError("TI araçları için geçerli, çıktı için yeni bir dizin gerekli.")
    model = Path(__file__).resolve().parents[1] / "model" / "sentetik.onnx"
    rng = random.Random(718)
    with TemporaryDirectory(dir=destination.parent) as temp:
        artifacts = Path(temp) / "artifacts"
        artifacts.mkdir()
        options = {"artifacts_folder": str(artifacts), "tidl_tools_path": str(tools),
                   "tensor_bits": 8, "advanced_options:calibration_frames": 30,
                   "advanced_options:calibration_iterations": 3, "debug_level": 1}
        session = ort.InferenceSession(
            str(model), providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
            provider_options=[options, {}],
        )
        session.disable_fallback()
        print("Oturum sağlayıcıları", session.get_providers(), flush=True)
        for i in range(30):
            patch = np.frombuffer(road_patch(rng, i % 3), dtype=np.uint8)
            image = patch.astype(np.float32).reshape(1, 1, 32, 32) / 255
            session.run(None, {"road": image})
        del session
        if not any(artifacts.glob("*_tidl_net.bin")) or not any(artifacts.glob("*_tidl_io_*.bin")):
            raise RuntimeError("Derlenmiş TIDL ağı bulunamadı. Derleyici günlüğünü inceleyin.")
        artifacts.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    compile_model(parser.parse_args().target.resolve())
