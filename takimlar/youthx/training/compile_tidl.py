"""Compile a model with TI's SDK on its supported compilation host."""
import argparse
import os
from pathlib import Path
import sys

import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from youthx.evaluate import images
from youthx.model import feature_tensor, read_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", type=Path, required=True, help="Eğitimden ayrılmış etiketli kalibrasyon dizini")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "model" / "tidl")
    parser.add_argument("--model", type=Path, default=ROOT / "model" / "baseline.onnx")
    parser.add_argument("--frames", type=int, default=32)
    args = parser.parse_args()
    tools = os.environ.get("TIDL_TOOLS_PATH")
    if not tools or not Path(tools).is_dir():
        parser.error("TIDL_TOOLS_PATH geçerli bir TI 11.0 derleme dizini olmalı")
    if "TIDLCompilationProvider" not in ort.get_available_providers():
        parser.error("TI derleme ortamının TIDLCompilationProvider içeren ONNX Runtime sürümü gerekli")
    if args.frames < 2:
        parser.error("Kalibrasyonda en az iki görüntü gerekli")
    records = list(images(args.calibration))
    balanced = [record for pair in zip(
        (record for record in records if record[1] == 0),
        (record for record in records if record[1] == 1),
    ) for record in pair]
    if len(balanced) < args.frames:
        parser.error(f"Her iki sınıftan dengeli {args.frames} kalibrasyon örneği gerekli")
    args.artifacts.mkdir(parents=True, exist_ok=True)
    if any(args.artifacts.iterdir()):
        parser.error("Artefakt dizini boş olmalı; yeni bir çıktı dizini seçin")
    options = {
        "tidl_tools_path": tools,
        "artifacts_folder": str(args.artifacts.resolve()),
        "tensor_bits": "8",
        "debug_level": "2",
        "advanced_options:calibration_frames": str(args.frames),
        "advanced_options:calibration_iterations": "10",
    }
    providers = ["TIDLCompilationProvider", "CPUExecutionProvider"]
    session = ort.InferenceSession(
        str(args.model), providers=providers, provider_options=[options, {}],
    )
    if providers[0] not in session.get_providers():
        raise RuntimeError("TIDL derleme sağlayıcısı etkinleşmedi")
    for path, _ in balanced[:args.frames]:
        session.run(None, {"tiles": feature_tensor(read_image(path))})
    if not list(args.artifacts.rglob("*net.bin")):
        raise RuntimeError("TIDL ağ ikilisi üretilmedi; derleme günlüğünü kontrol edin")
    print(f"TIDL artefaktları: {args.artifacts}")


if __name__ == "__main__":
    main()
