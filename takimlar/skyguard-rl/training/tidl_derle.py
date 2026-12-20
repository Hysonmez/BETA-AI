"""Kesik ONNX modelini AM67A (J722S) TIDL hızlandırıcısı için derler.

x86 Ubuntu 22.04 + Python 3.10 + edgeai-tidl-tools (kartın Edge AI SDK sürümüyle aynı,
SDK 11.0 için 11_00_xx_00) gerektirir; Colab notebook'u bu ortamı kurar.
Derleme sonrası aynı ortamda TIDL emülasyonuyla test-seti üzerinde mAP ölçülür; böylece
8 bit nicemlemenin doğruluğa etkisi kart olmadan görülür.

Kullanım:
  export TIDL_TOOLS_PATH=/content/tidl_tools  LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:$LD_LIBRARY_PATH
  python3 tidl_derle.py --model ../model --kalibrasyon /content/veri/train/images --kare 32
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src" / "skyguard"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(KOK / "model"))
    ap.add_argument("--kalibrasyon", required=True, help="eğitim görüntüleri klasörü")
    ap.add_argument("--kare", type=int, default=32, help="kalibrasyon kare sayısı")
    ap.add_argument("--yineleme", type=int, default=5, help="kalibrasyon yinelemesi")
    ap.add_argument("--bit", type=int, default=8, choices=[8, 16])
    a = ap.parse_args()

    import cv2
    import onnxruntime as ort
    from tespit import letterbox

    araclar = os.environ.get("TIDL_TOOLS_PATH")
    if not araclar or not Path(araclar).is_dir():
        raise SystemExit("TIDL_TOOLS_PATH ayarlı değil")
    if "TIDLCompilationProvider" not in ort.get_available_providers():
        raise SystemExit(f"onnxruntime-tidl kurulu değil: {ort.get_available_providers()}")

    model_dir = Path(a.model)
    bilgi = json.loads((model_dir / "model_bilgi.json").read_text())
    onnx_yol = model_dir / bilgi["onnx"]
    boyut = int(bilgi["giris_boyutu"])
    art = model_dir / "artifacts"
    shutil.rmtree(art, ignore_errors=True)
    art.mkdir(parents=True)

    secenek = {
        "tidl_tools_path": araclar,
        "artifacts_folder": str(art),
        "tensor_bits": a.bit,
        "debug_level": int(os.environ.get("TIDL_DEBUG", "0")),
        "max_num_subgraphs": 16,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": a.kare,
        "advanced_options:calibration_iterations": a.yineleme,
        "advanced_options:add_data_convert_ops": 3,
        # AM67A (C7x MMA): TI model_zoo derlemeleriyle aynı nicemleme. Olmadan C7x
        # "TIVX_CMD_NODE_CREATE failed" ile ağı yüklemiyor (2026-12-20 kart testi).
        "advanced_options:quantization_scale_type": 4,
        "deny_list": "",
    }
    so = ort.SessionOptions()
    oturum = ort.InferenceSession(str(onnx_yol), providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                  provider_options=[secenek, {}], sess_options=so)
    giris = oturum.get_inputs()[0].name

    resimler = sorted(p for p in Path(a.kalibrasyon).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    random.Random(0).shuffle(resimler)
    print(f"Kalibrasyon: {a.kare} kare, {a.yineleme} yineleme, {a.bit} bit")
    for p in resimler[:a.kare]:
        img, _, _ = letterbox(cv2.imread(str(p)), boyut)
        x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        oturum.run(None, {giris: np.ascontiguousarray(x)})
    del oturum

    shutil.rmtree(art / "tempDir", ignore_errors=True)
    dosyalar = sorted(art.rglob("*"))
    toplam = sum(f.stat().st_size for f in dosyalar if f.is_file())
    print(f"Derlenen dosyalar ({toplam / 1e6:.1f} MB):")
    for f in dosyalar:
        if f.is_file():
            print(f"  {f.relative_to(art)}  {f.stat().st_size / 1e3:.0f} KB")
    alt = [f for f in dosyalar if f.name.endswith("_tidl_net.bin")]
    print(f"TIDL alt grafik sayısı: {len(alt)} (1 = bütün evrişim ağı hızlandırıcıda)")

    bilgi.update({"tidl_tensor_bits": a.bit, "tidl_kalibrasyon_kare": a.kare,
                  "tidl_alt_grafik": len(alt),
                  "tidl_tools_surumu": os.environ.get("TIDL_REL", "bilinmiyor")})
    (model_dir / "model_bilgi.json").write_text(json.dumps(bilgi, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
