"""TAYF 4-bloklu CNN modeli — yalnızca TIDL uyumlu standart katmanlar.

Katmanlar: Conv2d, BatchNorm2d, ReLU, MaxPool2d, AdaptiveAvgPool2d (GlobalAveragePool), Dropout, Linear.
Giriş: (B, 1, 128, 256) — onisleme.spektrogram çıktısı.
Çıkış: (B, 9) — sınıf logitleri.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TayfCNN(nn.Module):
    def __init__(self, num_classes: int = 9, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Blok 1: 1 -> 16 (128x256 -> 64x128)
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Blok 2: 16 -> 32 (64x128 -> 32x64)
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Blok 3: 32 -> 64 (32x64 -> 16x32)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Blok 4: 64 -> 64 (16x32 -> 8x16)
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(p=dropout)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.drop(x)
        return self.fc(x)
