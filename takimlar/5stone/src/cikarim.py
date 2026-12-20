"""Modeli çalıştırır. Derlenmiş TIDL dosyaları (model/artifacts) ve TIDLExecutionProvider varsa
hızlandırıcıyı, yoksa CPU'yu kullanır. Hangisinin kullanıldığı `saglayici` alanındadır."""
import os
from pathlib import Path
import numpy as np
import onnxruntime as ort
from ortak import on_isle

MODEL = Path(__file__).resolve().parent.parent / "model" / "model.onnx"


class Model:
    def __init__(self, yol=MODEL, is_parcacigi=4):
        yol = Path(yol)
        if not yol.is_file():
            raise SystemExit(f"Model bulunamadı: {yol}")
        ayar = ort.SessionOptions()
        ayar.intra_op_num_threads, ayar.inter_op_num_threads = is_parcacigi, 1
        derlenmis = yol.parent / os.environ.get("TIDL_DERLEME", "artifacts")  # ör. artifacts-8bit
        if "TIDLExecutionProvider" in ort.get_available_providers() and derlenmis.is_dir():
            tidl = {"artifacts_folder": str(derlenmis)}
            if os.environ.get("TIDL_TOOLS_PATH"):  # x86'da taklit (emülasyon) için gerekir
                tidl["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
            self.o = ort.InferenceSession(str(yol), ayar, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                          provider_options=[tidl, {}])
        else:
            self.o = ort.InferenceSession(str(yol), ayar, providers=["CPUExecutionProvider"])
        self.saglayici = self.o.get_providers()[0]
        self.hizlandirici = self.saglayici == "TIDLExecutionProvider"
        self.giris = self.o.get_inputs()[0].name

    def calistir(self, x):
        return self.o.run(None, {self.giris: x})[0][0, 0].astype(np.uint8)

    def __call__(self, bgr):
        return self.calistir(on_isle(bgr))
