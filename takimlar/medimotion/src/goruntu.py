"""Sentetik yol yaması için CPU referansı, ONNX Runtime ve TIDL çalıştırıcıları."""
import json
import math
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1] / "model"
LABELS = ("normal", "cukur", "kasis")


def classify(logits):
    if len(logits) != len(LABELS) or not all(math.isfinite(x) for x in logits):
        raise ValueError("Model çıkışı geçersiz.")
    top = max(logits)
    return LABELS[logits.index(top)], 1 / sum(math.exp(x - top) for x in logits)


class Reference:
    """ONNX çalışma ortamı olmayan kart için aynı ağırlıklarla CPU denetimi."""

    def __init__(self):
        self.params = json.loads((MODEL / "sentetik.json").read_text())
        self.tables = [[max(0, value / 255 * gain + bias) for value in range(256)]
                       for gain, bias in zip(self.params["gain"], self.params["offset"])]

    def predict(self, pixels):
        features = []
        for table in self.tables:
            pooled = [0.0] * 64
            for i, value in enumerate(pixels):
                pooled[i // 128 * 8 + i % 32 // 4] += table[value] / 16
            features.extend(pooled)
        weights = self.params["weights"]
        return [bias + sum(a * b for a, b in zip(features, weights[i*256:(i+1)*256]))
                for i, bias in enumerate(self.params["bias"])]


def tensor(pixels):
    import numpy as np
    return np.frombuffer(pixels, dtype=np.uint8).reshape(1, 1, 32, 32).astype(np.float32) / 255


class Onnx:
    def __init__(self, tidl, artifacts=None):
        import onnxruntime as ort

        self.tidl = tidl
        providers = ["CPUExecutionProvider"]
        if tidl:
            if "TIDLExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("TI ONNX Runtime ve TIDLExecutionProvider gerekli.")
            if not artifacts or not artifacts.is_dir() or not any(artifacts.iterdir()):
                raise ValueError("Derlenmiş TIDL dosyalarının dizinini belirtin.")
            providers.insert(0, ("TIDLExecutionProvider", {"artifacts_folder": str(artifacts)}))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(MODEL / "sentetik.onnx"),
                                            sess_options=options, providers=providers)
        self.session.disable_fallback()
        if tidl and "TIDLExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("TIDL oturumu etkinleşmedi.")

    def predict(self, pixels):
        logits = self.session.run(None, {"road": tensor(pixels)})[0][0].tolist()
        if self.tidl:
            stats = self.session.get_TI_benchmark_data()
            starts = [key for key in stats if key.startswith("ts:subgraph_")
                      and key.endswith("_proc_start")]
            if not any(stats.get(key[:-5] + "end", 0) > stats[key] for key in starts):
                raise RuntimeError("TIDL alt grafiğinin çalıştığı doğrulanamadı.")
        return logits
