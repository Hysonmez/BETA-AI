"""Yerel MLP kaydını yalnızca doğrulama oturumlarında yeniden değerlendirir."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.application.features import FEATURE_NAMES, INPUT_SHAPE
from src.application.preprocessing import DATASET_VERSION, PREPROCESSING_VERSION, Preprocessor
from .baselines.evaluate import load_inputs
from .benchmark import benchmark_predict
from .metrics import classification_metrics
from .models.mlp import LAYER_SIZES, SensorMLP
from .preprocessing import CONFIG
from .sessions import LABELS
from .storage import ROOT, training_metadata


CHECKPOINT = Path("data/checkpoints/rad_sentinel_mlp.pt")


@contextmanager
def cpu_run() -> Iterator[None]:
    """Çağıranın CPU rastgele sayı durumunu ve PyTorch ayarlarını korur."""
    threads = torch.get_num_threads()
    mode = torch.get_deterministic_debug_mode()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            yield
        finally:
            torch.set_deterministic_debug_mode(mode)
            torch.set_num_threads(threads)


def input_contract(root: Path, processor: Preprocessor) -> dict:
    if training_metadata(root) != (processor.training_seed, processor.training_windows):
        raise ValueError("Ön işlemci ve veri kümesi eşleşmiyor.")
    return {
        "data_origin": "synthetic",
        "dataset_version": DATASET_VERSION,
        "dataset_seed": processor.training_seed,
        "preprocessing_version": PREPROCESSING_VERSION,
        "preprocessing_sha256": sha256((root / CONFIG).read_text(encoding="utf-8").encode()).hexdigest(),
        "feature_names": list(FEATURE_NAMES),
        "input_shape": list(INPUT_SHAPE),
        "flatten_order": "C",
        "dtype": "float32",
        "layer_sizes": list(LAYER_SIZES),
        "class_order": list(LABELS),
    }


def make_loader(
    root: Path, split: str, processor: Preprocessor, batch_size: int, seed: int
) -> DataLoader:
    """Aşama 6'nın (N, 6, 11) → (N, 66) C sıralı girdisini bir kez FP32'ye çevirir."""
    x, y = load_inputs(root, split, processor)
    dataset = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y).long())
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=split == "train", num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )


@torch.inference_mode()
def score(model: SensorMLP, loader: DataLoader) -> tuple[dict, torch.Tensor]:
    """Bütün örnekler eşit ağırlıktadır. Son kısa partiyi de hesaba katar."""
    model.eval()
    outputs, targets = [], []
    for x, y in loader:
        outputs.append(model(x))
        targets.append(y)
    logits, labels = torch.cat(outputs), torch.cat(targets)
    if not torch.isfinite(logits).all():
        raise ValueError("MLP sonlu olmayan sınıf skoru üretti.")
    loss = nn.CrossEntropyLoss()(logits, labels)
    if not torch.isfinite(loss):
        raise ValueError("Sonlu olmayan değerlendirme kaybı.")
    metrics = classification_metrics(labels.numpy(), logits.argmax(dim=1).numpy())
    return {"loss": loss.item(), **metrics}, logits


def logits_digest(logits: torch.Tensor) -> str:
    return sha256(logits.contiguous().numpy().tobytes()).hexdigest()


def load_checkpoint(root: Path, processor: Preprocessor) -> tuple[SensorMLP, dict]:
    """Yalnızca ağırlıklar ve temel veri türlerinden oluşan yerel kaydı yükler."""
    checkpoint = torch.load(root / CHECKPOINT, map_location="cpu", weights_only=True)
    if (
        checkpoint.get("format_version") != 1
        or checkpoint.get("contract") != input_contract(root, processor)
    ):
        raise ValueError("MLP kaydı ile özellik, sınıf veya ön işleme sözleşmesi uyuşmuyor.")
    model = SensorMLP()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, checkpoint


class MLPPredictor:
    """Tek pencerelik PC zamanlamasını ortak predict arayüzüne bağlar."""

    def __init__(self, model: SensorMLP) -> None:
        self.model = model.eval()

    @torch.inference_mode()
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model(torch.from_numpy(X)).argmax(dim=1).numpy()


@cpu_run()
def evaluate_checkpoint(root: Path = ROOT, *, expected_logits: torch.Tensor | None = None) -> dict:
    processor = Preprocessor.load(root / CONFIG)
    model, checkpoint = load_checkpoint(root, processor)
    config = checkpoint["training_config"]
    loader = make_loader(root, "validation", processor, config["batch_size"], config["seed"])
    metrics, logits = score(model, loader)
    digest = logits_digest(logits)
    if digest != checkpoint["validation_logits_sha256"] or (
        expected_logits is not None and not torch.equal(logits, expected_logits)
    ):
        raise ValueError("Yeniden yüklenen doğrulama skorları en iyi epoch ile eşleşmiyor.")

    x, _ = loader.dataset.tensors
    predicted, latency = benchmark_predict(MLPPredictor(model), x.numpy())
    if not np.array_equal(predicted, logits.argmax(dim=1).numpy()):
        raise ValueError("Tek pencere ve toplu tahminlerin sınıfları uyuşmuyor.")
    return {
        "split": "validation",
        "windows": len(loader.dataset),
        "epoch": checkpoint["epoch"],
        "metrics": metrics,
        "validation_logits_sha256": digest,
        "reload_logits_identical": True,
        "single_and_batch_classes_identical": True,
        "inference": latency,
        "checkpoint_size_bytes": (root / CHECKPOINT).stat().st_size,
    }


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(evaluate_checkpoint(), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
