"""Sentetik çevresel kayıt bütünlüğü için deterministik CPU eğitimi."""

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import sklearn
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.application.preprocessing import Preprocessor
from .evaluate_mlp import (
    CHECKPOINT, cpu_run, evaluate_checkpoint, input_contract, logits_digest, make_loader, score,
)
from .models.mlp import SensorMLP
from .preprocessing import CONFIG, fit_training
from .sessions import SPLITS
from .storage import ROOT


TRAINING_CONFIG = Path("training/training_config.json")
RESULTS = Path("docs/mlp_training_results.json")


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    batch_size: int
    learning_rate: float
    max_epochs: int
    patience: int
    min_delta: float

    def __post_init__(self) -> None:
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("Geçersiz eğitim seed değeri.")
        for n in (self.batch_size, self.max_epochs, self.patience):
            if type(n) is not int or n <= 0:
                raise ValueError("Parti boyutu, epoch sınırı ve sabır pozitif tam sayı olmalı.")
        for value in (self.learning_rate, self.min_delta):
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError("Öğrenme oranı ve asgari iyileşme sonlu sayı olmalı.")
        if self.learning_rate <= 0 or self.min_delta < 0:
            raise ValueError("Öğrenme oranı pozitif, asgari iyileşme negatif olmayan sayı olmalı.")

    @classmethod
    def load(cls, path: Path) -> "TrainingConfig":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def train_epoch(
    model: SensorMLP, loader: DataLoader, optimizer: torch.optim.Optimizer, criterion: nn.Module
) -> None:
    model.train()
    for x, y in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        if not torch.isfinite(loss):
            raise ValueError("Sonlu olmayan eğitim kaybı.")
        loss.backward()
        optimizer.step()


def _summary(metrics: dict) -> dict:
    return {key: metrics[key] for key in (
        "loss", "accuracy", "macro_f1", "macro_precision", "macro_recall"
    )}


def _write_json(path: Path, value: dict) -> None:
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


@cpu_run()
def train(root: Path = ROOT, config: TrainingConfig | None = None) -> dict:
    config = config or TrainingConfig.load(root / TRAINING_CONFIG)
    torch.default_generator.manual_seed(config.seed)
    processor = Preprocessor.load(root / CONFIG)
    contract = input_contract(root, processor)
    if processor != fit_training(root):
        raise ValueError("Kayıtlı ön işleme katsayıları eğitim kümesiyle uyuşmuyor.")

    training = make_loader(root, "train", processor, config.batch_size, config.seed)
    validation = make_loader(root, "validation", processor, config.batch_size, config.seed)
    # Her iki kaybı da epoch sonunda, sabit ağırlıklarla ve aynı satır sırasıyla ölç.
    train_eval = DataLoader(training.dataset, batch_size=config.batch_size, shuffle=False)
    model = SensorMLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history = []
    best_loss = patience_anchor = float("inf")
    stale = 0
    start = perf_counter_ns()
    for epoch in range(1, config.max_epochs + 1):
        train_epoch(model, training, optimizer, criterion)
        train_scores, _ = score(model, train_eval)
        val_scores, logits = score(model, validation)
        history.append({
            "epoch": epoch, "train": _summary(train_scores), "validation": _summary(val_scores)
        })
        loss = val_scores["loss"]
        # Küçük iyileşmeler de en iyi kayda alınır. min_delta yalnızca sabır içindir.
        if loss < best_loss:
            best_loss = loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            best_logits = logits
            best_train = train_scores
        if patience_anchor - loss > config.min_delta:
            patience_anchor, stale = loss, 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    elapsed_ms = (perf_counter_ns() - start) / 1_000_000

    path = root / CHECKPOINT
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": 1,
        "contract": contract,
        "training_config": asdict(config),
        "epoch": best_epoch,
        "state_dict": best_state,
        "validation_logits_sha256": logits_digest(best_logits),
    }, path)
    _write_json(path.with_name("training_config.json"), asdict(config))
    evaluation = evaluate_checkpoint(root, expected_logits=best_logits)
    if _summary(evaluation["metrics"]) != history[best_epoch - 1]["validation"]:
        raise ValueError("Kaydedilen modelin metrikleri en iyi epoch ile uyuşmuyor.")

    report = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        **contract,
        "physical_validation": False,
        "test_evaluated": False,
        "environment": {
            "device": "PC CPU", "platform": platform.platform(), "processor": platform.processor(),
            "python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__, "scikit_learn": sklearn.__version__,
            "torch_threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "model": {
            "name": "SensorMLP", "activation": "ReLU", "output": "logits",
            "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        },
        "training_config": asdict(config),
        "optimizer": "Adam",
        "loss_function": "CrossEntropyLoss",
        "best_epoch": best_epoch,
        "selection": "minimum validation loss",
        "epochs_completed": len(history),
        "stopped_early": len(history) < config.max_epochs,
        "training_time_ms": elapsed_ms,
        "timing_scope": "epoch loop including train and validation scoring, excluding disk IO",
        "training": {
            "split": "train", "sessions": SPLITS["train"],
            "windows": len(training.dataset), "metrics": best_train,
        },
        "evaluation": {**evaluation, "sessions": SPLITS["validation"]},
        "checkpoint": CHECKPOINT.as_posix(),
        "history": history,
    }
    _write_json(root / RESULTS, report)
    return report


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = train()
    scores = report["evaluation"]["metrics"]
    print("Tamamlanan epoch", report["epochs_completed"], "en iyi epoch", report["best_epoch"])
    print("Sentetik doğrulama kaybı", scores["loss"], "makro F1", scores["macro_f1"])
    print("Yeniden yükleme doğrulandı.", RESULTS.as_posix())


if __name__ == "__main__":
    main()
