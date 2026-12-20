"""Genel çevresel kayıt bütünlüğü için beş ham sınıf skoru üretir."""

from math import prod

import torch
from torch import nn

from src.application.features import INPUT_SHAPE
from training.sessions import LABELS


WIDTH = prod(INPUT_SHAPE)
LAYER_SIZES = (WIDTH, 32, 16, len(LABELS))


class SensorMLP(nn.Module):
    """Her satır, zaman sırasıyla düzleştirilmiş tek bir 6 × 11 penceredir."""

    def __init__(self) -> None:
        super().__init__()
        inputs, first, second, outputs = LAYER_SIZES
        self.layers = nn.Sequential(
            nn.Linear(inputs, first),
            nn.ReLU(),
            nn.Linear(first, second),
            nn.ReLU(),
            nn.Linear(second, outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Sayısal denetimler Python tarafında kalır. Ağ yalnızca Linear ve ReLU içerir.
        if not torch.jit.is_tracing() and not torch.compiler.is_compiling():
            if not isinstance(x, torch.Tensor) or x.dtype != torch.float32:
                raise TypeError("Girdi float32 tensör olmalı.")
            if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != WIDTH:
                raise ValueError(f"Beklenen girdi boyutu (N, {WIDTH}), N > 0.")
            if not torch.isfinite(x).all():
                raise ValueError("MLP girdisi sonlu olmalı.")
        return self.layers(x)
