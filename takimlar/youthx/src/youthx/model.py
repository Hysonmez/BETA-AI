"""Shared feature extraction and equivalent NumPy/ONNX tile classifiers."""
from pathlib import Path

import numpy as np

SIZE = 64
TILES = 8


def read_pgm(path: Path):
    with path.open("rb") as image:
        if image.readline().strip() != b"P5":
            raise ValueError(f"PGM P5 bekleniyor: {path}")
        dimensions = image.readline()
        while dimensions.startswith(b"#"):
            dimensions = image.readline()
        width, height = map(int, dimensions.split())
        if width < 2 or height < 2 or image.readline().strip() != b"255":
            raise ValueError(f"8 bit PGM bekleniyor: {path}")
        raw = image.read()
    if len(raw) != width * height:
        raise ValueError(f"Eksik PGM: {path}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width).astype(np.float32) / 255


def read_image(path: Path):
    if path.suffix.lower() == ".pgm":
        return read_pgm(path)
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255


def write_pgm(path: Path, gray):
    height, width = gray.shape
    pixels = (np.clip(gray, 0, 1) * 255).astype(np.uint8)
    path.write_bytes(f"P5\n{width} {height}\n255\n".encode() + pixels.tobytes())


def feature_tensor(gray):
    if gray.ndim != 2 or min(gray.shape) < 2:
        raise ValueError("2B gri görüntü gerekli")
    # Area sampling preserves small marks better than one nearest-neighbour sample.
    height, width = gray.shape
    stride_y, stride_x = max(1, height // (SIZE * 2)), max(1, width // (SIZE * 2))
    compact = gray[::stride_y, ::stride_x]
    grid_y = np.minimum((np.arange(SIZE * 2) * compact.shape[0]) // (SIZE * 2), compact.shape[0] - 1)
    grid_x = np.minimum((np.arange(SIZE * 2) * compact.shape[1]) // (SIZE * 2), compact.shape[1] - 1)
    reduced = compact[np.ix_(grid_y, grid_x)].reshape(SIZE, 2, SIZE, 2).mean(axis=(1, 3))
    level = np.median(reduced)
    fine = reduced.reshape(TILES, SIZE // TILES, TILES, SIZE // TILES)
    blocks = reduced.reshape(SIZE // 4, 4, SIZE // 4, 4).mean(axis=(1, 3))
    coarse = blocks.reshape(TILES, 2, TILES, 2)
    features = (
        np.maximum(level - fine.min(axis=(1, 3)), 0),
        np.maximum(level - coarse.min(axis=(1, 3)), 0),
        np.maximum(coarse.max(axis=(1, 3)) - level, 0),
    )
    return np.stack(features).astype(np.float32)[None, ...]


class Detector:
    def __init__(self, model: Path, backend: str, artifacts: Path = None):
        self.backend = backend
        if backend == "numpy":
            with np.load(model) as weights:
                self.weight = weights["weight"].reshape(3)
                self.bias = float(weights["bias"].item())
            self.provider = "NumPy CPU"
            return

        import onnxruntime as ort

        provider = "TIDLExecutionProvider" if backend == "tidl" else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"ONNX Runtime sağlayıcısı kurulu değil: {provider}")
        options = None
        if backend == "tidl":
            if artifacts is None or not artifacts.is_dir() or not any(artifacts.iterdir()):
                raise RuntimeError("Derlenmiş TIDL artefakt dizini gerekli")
            options = [{"artifacts_folder": str(artifacts.resolve()), "debug_level": "0"}]
        self.session = ort.InferenceSession(str(model), providers=[provider], provider_options=options)
        if provider not in self.session.get_providers():
            raise RuntimeError(f"ONNX Runtime sağlayıcısı etkinleşmedi: {provider}")
        self.provider = provider

    def detect(self, gray):
        tensor = feature_tensor(gray)
        if self.backend == "numpy":
            logits = np.einsum("c,cyx->yx", self.weight, tensor[0]) + self.bias
        else:
            logits = self.session.run(None, {"tiles": tensor})[0][0, 0]
        tile = tuple(int(v) for v in np.unravel_index(np.argmax(logits), logits.shape))
        score = 1 / (1 + np.exp(-np.clip(float(logits[tile]), -40, 40)))
        return float(score), tile
