"""T3 Gemstone O1 (TI AM67A / C7x-MMA) için v2 Ses Modeli TIDL INT8 derleme betiği.

x86-64 Ubuntu üzerinde TI edgeai-tidl-tools 11_00_06_00 (AM67A) ortamında çalıştırılır:
  export TIDL_TOOLS_PATH=/path/to/edgeai-tidl-tools/tools/AM67A/tidl_tools
  export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:${LD_LIBRARY_PATH:-}
  python3 training/compile_tidl_ses_v2.py --calib-dir /path/to/calib_data

İki adım uygular:
1. Havuzlama düzeltmesi: özellik haritasının tamamını kaplayan `AveragePool` (çekirdek 2x10)
   düğümü `GlobalAveragePool` ile değiştirilir. TIDL kare olmayan 2x10 çekirdeği hızlandırıcıya
   almadığı için model iki alt grafiğe bölünüyor ve kalibrasyon takılıyordu. Çekirdek haritanın
   tamamını kapladığından iki işlem matematiksel olarak aynıdır; ağırlıklar değişmez ve FP32
   çıktı birebir korunur (betik bunu kalibrasyon tensörleri üzerinde doğrular).
2. INT8 derleme: `quantization_scale_type` verilmez (TIDL varsayılanı); çıktı klasöründe yalnızca
   kartın ihtiyaç duyduğu dosyalar bırakılır (`tempDir` silinir).

Kalibrasyon verisi test-seti dışından gelmelidir.
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import shape_inference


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


def havuzlamayi_global_yap(onnx_yolu: Path) -> int:
    """Haritanın tamamını kaplayan AveragePool düğümlerini GlobalAveragePool yapar; değişen düğüm sayısını döndürür."""
    model = onnx.load(str(onnx_yolu))
    sekiller = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in shape_inference.infer_shapes(model).graph.value_info
    }
    degisen = 0
    for dugum in model.graph.node:
        if dugum.op_type != "AveragePool":
            continue
        oz = {a.name: list(a.ints) for a in dugum.attribute if a.ints}
        harita = sekiller.get(dugum.input[0], [])[2:]
        if oz.get("kernel_shape") == harita and not any(oz.get("pads", [0, 0, 0, 0])):
            dugum.op_type = "GlobalAveragePool"
            del dugum.attribute[:]
            degisen += 1
    if degisen:
        onnx.checker.check_model(model)
        onnx.save(model, str(onnx_yolu))
    return degisen


def main() -> None:
    ap = argparse.ArgumentParser(description="Gemstone Audio V2 TIDL INT8 Derleyici")
    ap.add_argument("--onnx", type=Path, default=Path("model/ses/gemstone_audio_v2.onnx"))
    ap.add_argument("--calib-dir", type=Path, required=True, help="(1, 3, 64, 301) float32 .npy kalibrasyon tensörleri")
    ap.add_argument("--out", type=Path, default=Path("model/ses/artifacts"))
    ap.add_argument("--tensor-bits", type=int, default=8, choices=[8, 16])
    ap.add_argument("--calib-frames", type=int, default=96)
    ap.add_argument("--calib-iters", type=int, default=5)
    args = ap.parse_args()

    if "TIDLCompilationProvider" not in ort.get_available_providers():
        raise RuntimeError("TIDLCompilationProvider bulunamadı. TI edgeai-tidl-tools (AM67A) venv ortamında çalıştırın.")
    tidl_tools = _tidl_tools_bul()
    if not tidl_tools:
        raise RuntimeError("TIDL_TOOLS_PATH ayarlı değil ve AM67A tidl_tools klasörü bulunamadı.")

    tum = sorted(glob.glob(str(args.calib_dir / "*.npy")))
    if not tum:
        raise RuntimeError(f"Kalibrasyon tensörü bulunamadı: {args.calib_dir}")
    secim = np.linspace(0, len(tum) - 1, min(args.calib_frames, len(tum))).round().astype(int)
    calib = [np.load(tum[i]).astype(np.float32) for i in secim]

    # 1) Havuzlama düzeltmesi ve FP32 eşdeğerlik doğrulaması
    once = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    giris = once.get_inputs()[0].name
    ref = [once.run(None, {giris: x})[0] for x in calib]
    del once
    degisen = havuzlamayi_global_yap(args.onnx)
    if degisen:
        sonra = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
        fark = max(float(np.abs(sonra.run(None, {giris: x})[0] - r).max()) for x, r in zip(calib, ref))
        del sonra
        print(f"[SES-V2] {degisen} AveragePool -> GlobalAveragePool; en büyük FP32 logit farkı = {fark:.3g}")
        if fark > 1e-4:
            raise RuntimeError("Havuzlama dönüşümü FP32 çıktıyı değiştirdi; derleme durduruldu.")

    # 2) INT8 derleme
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    compile_options = {
        "tidl_tools_path": tidl_tools,
        "artifacts_folder": str(args.out.resolve()),
        "tensor_bits": int(args.tensor_bits),
        "accuracy_level": 1,
        "advanced_options:calibration_frames": len(calib),
        "advanced_options:calibration_iterations": int(args.calib_iters),
        "debug_level": 1,
    }
    sess = ort.InferenceSession(
        str(args.onnx),
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[compile_options, {}],
    )
    for i, x in enumerate(calib, 1):
        sess.run(None, {giris: x})
        if i % 16 == 0 or i == len(calib):
            print(f"[SES-V2] Kalibrasyon: {i}/{len(calib)}", flush=True)
    del sess

    # Karta yalnızca *.bin ve *.txt gider; ara dosyalar silinir.
    shutil.rmtree(args.out / "tempDir", ignore_errors=True)
    meta = (args.out / "onnxrtMetaData.txt").read_text(encoding="utf-8", errors="ignore")
    print(f"[TAMAM] Alt grafik sayısı: {meta.count('subGraphName=')} -> {args.out.resolve()}")


if __name__ == "__main__":
    main()
