"""ONNX → TIDL (AM67A, 8 bit) derlemesi. Kalibrasyon: doğrulama setinden karışık N kare (dronlu + dronsuz)."""
import os, sys, random, json, shutil
from pathlib import Path
import numpy as np, onnxruntime as ort
sys.path.insert(0, sys.argv[5])                       # takım src/ → degerlendir.on_isle (kartla AYNI ön işleme)
from degerlendir import on_isle, goruntu_oku, VARSAYILAN
model, prototxt, test_seti, cikti = map(Path, sys.argv[1:5]); N = int(sys.argv[6]) if len(sys.argv) > 6 else 64
b = dict(VARSAYILAN); b.update(json.loads((model.parent / "model_bilgisi.json").read_text()))
tt = os.environ["TIDL_TOOLS_PATH"]
shutil.rmtree(cikti, ignore_errors=True); cikti.mkdir(parents=True)
g = sorted((test_seti / "goruntuler").iterdir()); random.Random(0).shuffle(g)
dronlu = [p for p in g if (test_seti / "etiketler" / (p.stem + ".txt")).read_text().strip()]
dronsuz = [p for p in g if p not in set(dronlu)]
kal = dronlu[: int(N * 0.75)] + dronsuz[: N - int(N * 0.75)]
ayar = {
    "tidl_tools_path": tt, "artifacts_folder": str(cikti), "tensor_bits": int(os.environ.get("BIT", "8")), "debug_level": 1, "accuracy_level": 1,
    "advanced_options:calibration_frames": len(kal), "advanced_options:calibration_iterations": int(os.environ.get("N_TUR", "12")),
    "advanced_options:c7x_firmware_version": "11_00_00_00",
    "object_detection:meta_arch_type": 6, "object_detection:meta_layers_names_list": str(prototxt),
}
if os.environ.get("ADC"): ayar["advanced_options:add_data_convert_ops"] = int(os.environ["ADC"])  # 3 = giriş/çıkış dönüşümü hızlandırıcıda
if os.environ.get("ON16"): ayar["advanced_options:output_feature_16bit_names_list"] = os.environ["ON16"]  # karma hassasiyet
print("ayar:", json.dumps(ayar, indent=1), flush=True)
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
o = ort.InferenceSession(str(model), providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                         provider_options=[ayar, {}], sess_options=so)
ad = o.get_inputs()[0].name
for i, p in enumerate(kal):
    x, _ = on_isle(goruntu_oku(p), b); o.run(None, {ad: x})
    if i % 16 == 0: print(f"kalibrasyon {i+1}/{len(kal)}", flush=True)
del o
print("DERLEME_TAMAM", sorted(os.listdir(cikti)), flush=True)
