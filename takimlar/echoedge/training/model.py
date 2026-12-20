"""TI AM67A TIDL (%100 Hızlandırıcı) uyumlu küçük 2B CNN sismik sınıflandırıcı."""

from __future__ import annotations

import torch
import torch.nn as nn


class DepthwiseSeparableBlock(nn.Module):
    """Yalnızca TIDL destekli operatörlerden (Conv2d, BN, ReLU6) oluşan blok."""

    def __init__(self, in_ch: int, out_ch: int, pool: bool = False) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=1, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SeismicNetTiny(nn.Module):
    """[B, 3, 32, 32] spektrogram tensörünü [B, 2] sınıflarına ayıran hafif 2B CNN.

    AdaptiveAvgPool2d yerine sabit AvgPool2d(kernel_size=4) kullanılır; böylece
    ONNX export sırasında dinamik şekil veya CPU fallback operatörü oluşmaz.
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=True),
        )
        self.stage1 = DepthwiseSeparableBlock(16, 32, pool=True)   # 16x16 -> 8x8
        self.stage2 = DepthwiseSeparableBlock(32, 64, pool=True)   # 8x8 -> 4x4
        self.stage3 = DepthwiseSeparableBlock(64, 96, pool=False)  # 4x4 -> 4x4
        self.pool = nn.AvgPool2d(kernel_size=4, stride=4)          # 4x4 -> 1x1
        self.classifier = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(p=dropout),
            nn.Linear(96, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    """Eğitilebilir toplam parametre sayısını döndürür."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
