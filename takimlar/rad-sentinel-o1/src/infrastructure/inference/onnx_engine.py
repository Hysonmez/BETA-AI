"""Ortak ONNX sözleşmesi ve varsayılan yerel CPU sağlayıcısı."""

from collections.abc import Sequence
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ...application.features import FEATURE_NAMES, INPUT_SHAPE, Observation
from ...application.ports import ModelInferenceProvider
from ...application.preprocessing import DATASET_VERSION, PREPROCESSING_VERSION, Preprocessor
from ...application.window import EnvironmentalWindow, WindowPrediction
from ...domain import SensorReading
from .contract import (
    CONTRACT_KEY, CPU_PROVIDER, INPUT_NAME, INPUT_SIZE, METADATA, MODEL, MODEL_VERSION, OPSET,
    OUTPUT_NAME, OUTPUT_SIZE, PREPROCESSING, ROOT, canonical, manifest, preprocessing_digest,
)


def cpu_session(payload: bytes) -> ort.InferenceSession:
    """Üretim ve saf model zamanlaması aynı CPU ayarlarını kullanır."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(payload, sess_options=options, providers=[CPU_PROVIDER])


class OnnxEngine(ModelInferenceProvider):
    """Model ve ön işleme dosyalarını bir kez yükler. Ağ bağlantısı kullanmaz."""

    requested_provider = CPU_PROVIDER
    experimental = False

    def _create_session(self, path: Path, payload: bytes) -> ort.InferenceSession:
        session = cpu_session(payload)
        actual = tuple(session.get_providers())
        if actual != (CPU_PROVIDER,):
            raise RuntimeError(f"CPU oturumu bekleniyordu. Gerçek sağlayıcılar {actual}.")
        return session

    def __init__(
        self, root: Path = ROOT, *, model_path: Path = MODEL,
        metadata_path: Path = METADATA, preprocessing_path: Path = PREPROCESSING,
    ) -> None:
        payload = (root / model_path).read_bytes()
        metadata = json.loads((root / metadata_path).read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or metadata.get("sha256") != sha256(payload).hexdigest():
            raise ValueError("ONNX dosyası ile SHA-256 özeti uyuşmuyor.")
        self._processor = Preprocessor.load(root / preprocessing_path)
        self._session = self._create_session(root / model_path, payload)
        embedded = self._session.get_modelmeta().custom_metadata_map.get(CONTRACT_KEY)
        if not embedded or canonical(metadata) != canonical(manifest(json.loads(embedded), payload)):
            raise ValueError("Metadata ve gömülü model sözleşmesi farklı.")
        expected = {
            "model_name": MODEL.stem, "model_version": MODEL_VERSION, "opset": OPSET,
            "input_name": INPUT_NAME, "input_shape": list(INPUT_SIZE), "input_dtype": "float32",
            "output_name": OUTPUT_NAME, "output_shape": list(OUTPUT_SIZE), "output_dtype": "float32",
            "output_kind": "logits", "feature_order": list(FEATURE_NAMES),
            "window_shape": list(INPUT_SHAPE), "flatten_order": "C",
            "preprocessing_version": PREPROCESSING_VERSION,
            "preprocessing_sha256": preprocessing_digest(root, preprocessing_path),
            "dataset_version": DATASET_VERSION,
        }
        if any(metadata.get(k) != v for k, v in expected.items()):
            raise ValueError("Ön işleme veya model sözleşmesi uyuşmuyor.")
        for nodes, name, shape in (
            (self._session.get_inputs(), INPUT_NAME, INPUT_SIZE),
            (self._session.get_outputs(), OUTPUT_NAME, OUTPUT_SIZE),
        ):
            if len(nodes) != 1 or (nodes[0].name, tuple(nodes[0].shape), nodes[0].type) != (
                name, shape, "tensor(float)"
            ):
                raise ValueError(f"ONNX Runtime tensör sözleşmesi geçersiz: {name}")
        self.class_labels = tuple(metadata["class_labels"])
        if len(self.class_labels) != OUTPUT_SIZE[1] or len(set(self.class_labels)) != OUTPUT_SIZE[1]:
            raise ValueError("Sınıf listesi çıktı boyutuyla uyuşmuyor.")
        self.model_version = metadata["model_version"]
        self.preprocessing_version = metadata["preprocessing_version"]
        self.model_sha256 = metadata["sha256"]
        self.model_id = f"{MODEL.stem}/{self.model_version}"

    @property
    def providers(self) -> tuple[str, ...]:
        return tuple(self._session.get_providers())

    def prepare(self, records: Sequence[Observation]) -> np.ndarray:
        """Sabit ölçeklerle 6 × 11 matrisi satır sırasında tek bir FP32 girdiye çevirir."""
        matrix = self._processor.prepare(records)
        return np.asarray(matrix, dtype=np.float32).reshape(INPUT_SIZE, order="C")

    def predict_logits(self, x: np.ndarray) -> np.ndarray:
        """Önceden hazırlanmış tek pencereyi çalıştırır. Çıktı ham sınıf skorlarıdır."""
        if not isinstance(x, np.ndarray) or x.dtype != np.float32:
            raise TypeError("Girdi float32 NumPy dizisi olmalı.")
        if x.shape != INPUT_SIZE or not np.isfinite(x).all():
            raise ValueError(f"Sonlu {INPUT_SIZE} girdi gerekli.")
        logits = self._session.run([OUTPUT_NAME], {INPUT_NAME: x})[0]
        if logits.shape != OUTPUT_SIZE or logits.dtype != np.float32 or not np.isfinite(logits).all():
            raise ValueError("ONNX çıkışında şekil, tür veya sonluluk hatası.")
        return logits

    def predict(self, reading: SensorReading) -> WindowPrediction:
        if not isinstance(reading, EnvironmentalWindow):
            raise TypeError("Bu model altı çevresel gözlem içeren EnvironmentalWindow bekler.")
        return self.predict_prepared(reading, self.prepare(reading.observations))

    def predict_prepared(self, reading: EnvironmentalWindow, x: np.ndarray) -> WindowPrediction:
        """Aynı pencerenin ön işlemesini model çağrısından ayrı zamanlamayı sağlar."""
        scores = self.predict_logits(x)[0]
        index = int(scores.argmax())
        return WindowPrediction(
            reading=reading, model_id=self.model_id, value=float(index),
            class_label=self.class_labels[index], logits=tuple(map(float, scores)),
        )
