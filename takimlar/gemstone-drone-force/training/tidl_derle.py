"""ONNX modelini AM67A'nın C7x/MMA hızlandırıcısı için TIDL 11.0 ile derler (x86_64 Linux, TI edgeai-tidl-tools
11_00_06_00 ortamında; kurulum: contest/araclar/tidl/Dockerfile ve contest/TIDL_PLAN.md).

Kalibrasyon için test-seti dışındaki pencereler kullanılır (eğitim kayıtları); test verisi derlemeye girmez.

    TIDL_TOOLS_PATH=/opt/tidl_tools python3 tidl_derle.py --model model/prop_cnn.onnx --kalibrasyon kal.npy \
        --cikis model/tidl
Çıktı: model/tidl/ (allowedNode.txt, *_tidl_net.bin, *_tidl_io_1.bin, ...) ve derleme özeti tidl_ozet.json.
Aynı betik --dene ile derlenmiş modeli x86 üzerinde (C7x öykünmesi) çalıştırır ve CPU ile karşılaştırır.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort


def secenekler(cikis: Path, n_kal: int, hata_ayiklama: int) -> dict:
    return {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": str(cikis),
        "platform": "J7",
        "tensor_bits": 8,
        "accuracy_level": 1,
        "debug_level": hata_ayiklama,
        "advanced_options:calibration_frames": n_kal,
        "advanced_options:calibration_iterations": 20,
        "advanced_options:c7x_firmware_version": "11_00_00_00",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--kalibrasyon", type=Path, required=True, help="(N, 4, 1, 1000) float32 .npy, eğitim pencereleri")
    ap.add_argument("--cikis", type=Path, required=True)
    ap.add_argument("--hata-ayiklama", type=int, default=1)
    ap.add_argument("--dene", action="store_true", help="derlenmiş modeli x86 öykünmesinde çalıştır")
    a = ap.parse_args()
    X = np.load(a.kalibrasyon).astype(np.float32)
    n = min(len(X), 50)
    if not a.dene:
        if a.cikis.exists():
            shutil.rmtree(a.cikis)             # TIDL boş olmayan artifacts_folder'a yazmaz
        a.cikis.mkdir(parents=True)
        s = ort.InferenceSession(str(a.model), providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                 provider_options=[secenekler(a.cikis, n, a.hata_ayiklama), {}],
                                 sess_options=ort.SessionOptions())
        for i in range(n):
            s.run(None, {"imu": X[i:i + 1]})
        del s
        dosyalar = sorted(p.name for p in a.cikis.iterdir())
        print("derleme çıktıları:", dosyalar)
    tidl = ort.InferenceSession(str(a.model), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                provider_options=[{"artifacts_folder": str(a.cikis), "debug_level": 0}, {}],
                                sess_options=ort.SessionOptions())
    cpu = ort.InferenceSession(str(a.model), providers=["CPUExecutionProvider"])
    m = min(len(X), 200 if not a.dene else len(X))
    st = np.array([tidl.run(None, {"imu": X[i:i + 1]})[0].ravel()[0] for i in range(m)])
    sc = np.array([cpu.run(None, {"imu": X[i:i + 1]})[0].ravel()[0] for i in range(m)])
    ozet = {"ornek": m, "karar_uyumu": float(np.mean((st > 0) == (sc > 0))),
            "en_buyuk_logit_farki": float(np.abs(st - sc).max()), "ort_logit_farki": float(np.abs(st - sc).mean()),
            "tidl_saglayicilari": tidl.get_providers()}
    allowed = a.cikis / "allowedNode.txt"
    if allowed.exists():
        ozet["allowedNode.txt"] = allowed.read_text().split()
    print(json.dumps(ozet, indent=1))
    (a.cikis.parent / "tidl_ozet.json").write_text(json.dumps(ozet, indent=1) + "\n")


if __name__ == "__main__":
    main()
