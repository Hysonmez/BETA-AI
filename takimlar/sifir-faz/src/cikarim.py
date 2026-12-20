"""Model yükleme ve çıkarım. TIDL derleme çıktısı (model/tidl/) ve TIDLExecutionProvider varsa
CNN hızlandırıcıda çalışır; yoksa aynı ONNX modeli CPU'da çalışır (geliştirme bilgisayarı)."""
import json
import os

import numpy as np
import onnxruntime as ort


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class Model:
    def __init__(self, klasor, tidl=True):
        onnx_yol = os.path.join(klasor, "tapcnn.onnx")
        with open(os.path.join(klasor, "normalizasyon.json"), encoding="utf-8") as f:
            n = json.load(f)
        self.mu, self.sd = np.float32(n["ortalama"]), np.float32(n["std"])
        art = os.path.join(klasor, "tidl")
        so = ort.SessionOptions()
        so.log_severity_level = 3
        if tidl and "TIDLExecutionProvider" in ort.get_available_providers() and os.path.isdir(art) and os.listdir(art):
            self.s = ort.InferenceSession(
                onnx_yol, sess_options=so,
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{"artifacts_folder": art, "debug_level": 0}, {}])
            self.saglayici = "TIDL"
        else:
            self.s = ort.InferenceSession(onnx_yol, sess_options=so, providers=["CPUExecutionProvider"])
            self.saglayici = "CPU"
        self.girdi = self.s.get_inputs()[0].name

    def olasilik(self, logmel):
        """(64, 32) log-mel -> 3 sınıf olasılığı. Standardizasyon ve softmax CPU'da."""
        x = ((logmel - self.mu) / self.sd)[None, None].astype(np.float32)
        return softmax(self.s.run(None, {self.girdi: x})[0])[0]
