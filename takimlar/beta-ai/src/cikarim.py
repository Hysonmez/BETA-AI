"""ONNX Runtime oturumu: TIDL hızlandırıcısı (C7x/MMA) varsa onu, yoksa CPU'yu kullanır.

TIDL için model önce `kurulum.sh` ile derlenir (`model/tidl/` altına artefaktlar). Artefakt yoksa ya
da TIDLExecutionProvider kurulu değilse çıkarım A53 CPU'larında yapılır; seçilen sağlayıcı
sonuc.json'a ve canlı arayüze yazılır.
"""

from __future__ import annotations

from pathlib import Path

import onnxruntime as ort


def oturum_ac(model: Path):
    artefakt = model.parent / "tidl"
    secenek = ort.SessionOptions()
    secenek.intra_op_num_threads = 2
    if "TIDLExecutionProvider" in ort.get_available_providers() and (artefakt / "allowedNode.txt").exists():
        try:
            ot = ort.InferenceSession(
                str(model), secenek,
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{"artifacts_folder": str(artefakt), "debug_level": 0}, {}],
            )
            return ot, "TIDLExecutionProvider"
        except Exception as hata:  # TIDL açılamazsa CPU ile devam
            print(f"TIDL açılamadı, CPU kullanılacak: {hata}")
    return ort.InferenceSession(str(model), secenek, providers=["CPUExecutionProvider"]), "CPUExecutionProvider"
