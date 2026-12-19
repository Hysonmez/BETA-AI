"""model.onnx'i TIDL hızlandırıcısı için derler (TI edgeai-tidl-tools, SDK 11.0, x86 Linux / Docker).

TIDL derlemesi TI'nin x86 araçlarıyla yapılır; çıktı klasörü (model/tidl/) karta kopyalanır.
Kalibrasyon için test setinden bağımsız kareler verin (biz scikit-image örnek görüntülerinden kırpılmış 24 kare kullandık).

  export TIDL_TOOLS_PATH=/.../edgeai-tidl-tools/tidl_tools   # SDK 11.0 sürümü
  python3 training/tidl_derle.py --kalibrasyon kalibrasyon_kareleri/ --cikti model/tidl
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cekirdek import Segmentor, goruntu_oku  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model/model.onnx")
    ap.add_argument("--kalibrasyon", required=True, help="kalibrasyon görüntüleri klasörü")
    ap.add_argument("--cikti", default="model/tidl")
    ap.add_argument("--kare", type=int, default=20)
    a = ap.parse_args()

    araclar = os.environ.get("TIDL_TOOLS_PATH")
    if not araclar:
        raise SystemExit("TIDL_TOOLS_PATH tanımlı değil (edgeai-tidl-tools/tidl_tools)")
    Path(a.cikti).mkdir(parents=True, exist_ok=True)
    yollar = sorted(p for p in Path(a.kalibrasyon).iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"})[: a.kare]
    secenekler = {
        "tidl_tools_path": araclar,
        "artifacts_folder": a.cikti,
        "tensor_bits": 8,
        "accuracy_level": 1,
        "debug_level": 0,
        "advanced_options:calibration_frames": len(yollar),
        "advanced_options:calibration_iterations": 5,
    }
    # PyTorch dışa aktarımındaki Shape/Slice/Concat zincirlerini sabitle (yoksa TIDL "Unknown input dimension" der)
    import onnx
    from onnxsim import simplify
    m, ok = simplify(onnx.load(a.model), overwrite_input_shapes={"input": [1, 3, 256, 256]})
    sade = str(Path(a.cikti).parent / "model_sade.onnx")
    onnx.save(onnx.shape_inference.infer_shapes(m), sade)
    print("onnxsim:", ok, "->", sade, "(bunu model/model.onnx olarak kullanın)")
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    oturum = ort.InferenceSession(
        sade, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[secenekler, {}], sess_options=so,
    )
    girdi = oturum.get_inputs()[0].name
    for y in yollar:  # kalibrasyon: her kare bir kez çalıştırılır
        oturum.run(None, {girdi: Segmentor.on_isle(goruntu_oku(y))})
    print("Derleme bitti:", a.cikti, sorted(os.listdir(a.cikti)))


if __name__ == "__main__":
    main()
