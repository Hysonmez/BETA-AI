"""EfficientAD-S ağları: PDN-S (Patch Description Network, küçük) öğretmen ve öğrenci.

Mimari (Batzner vd., "EfficientAD", WACV 2024; anomalib ve nelson1425/EfficientAD ile aynı):
    Conv 4×4 (3→128) · ReLU · AvgPool 2×2/2 · Conv 4×4 (128→256) · ReLU · AvgPool 2×2/2
    · Conv 3×3 (256→256) · ReLU · Conv 4×4 (256→384)
Dolgu YOK (padding=False): 256×256 giriş → 56×56×384 çıkış. Dolgusuz olması, ImageNet
normalizasyonunun ilk konvolüsyona birebir gömülmesini sağlar (onnx_disa_aktar.py).
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import torch
from torch import nn

KANAL = 384
IMAGENET_ORT = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
OGRETMEN_ADRESI = ("https://github.com/openvinotoolkit/anomalib/releases/download/"
                   "efficientad_pretrained_weights/efficientad_pretrained_weights.zip")


class PDNKucuk(nn.Module):
    def __init__(self, cikis_kanali: int = KANAL):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 128, kernel_size=4)
        self.conv2 = nn.Conv2d(128, 256, kernel_size=4)
        self.conv3 = nn.Conv2d(256, 256, kernel_size=3)
        self.conv4 = nn.Conv2d(256, cikis_kanali, kernel_size=4)
        self.havuz = nn.AvgPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU(inplace=False)

    def govde(self, x: torch.Tensor) -> torch.Tensor:
        """Son konvolüsyondan önceki özellikler (256×59×59)."""
        x = self.havuz(self.relu(self.conv1(x)))
        x = self.havuz(self.relu(self.conv2(x)))
        return self.relu(self.conv3(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv4(self.govde(x))


def imagenet_normalle(x01: torch.Tensor) -> torch.Tensor:
    """[0, 1] aralığındaki (N, 3, H, W) görüntüyü ImageNet istatistikleriyle normalize eder."""
    ort = torch.tensor(IMAGENET_ORT, device=x01.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x01.device).view(1, 3, 1, 1)
    return (x01 - ort) / std


def agirliklari_yukle(ag: PDNKucuk, durum: dict) -> None:
    """anomalib (conv1.weight …) ya da nelson1425 (0.weight, 3.weight …) biçimindeki ağırlıkları yükler.

    Konvolüsyon ağırlıkları dosyadaki sıralarıyla eşlenir; şekiller tutmazsa hata verir.
    """
    if "state_dict" in durum:
        durum = durum["state_dict"]
    agirliklar = [(k, v) for k, v in durum.items() if k.endswith("weight") and v.ndim == 4]
    sapmalar = [(k, v) for k, v in durum.items() if k.endswith("bias") and v.ndim == 1]
    hedefler = [ag.conv1, ag.conv2, ag.conv3, ag.conv4]
    if len(agirliklar) != 4 or len(sapmalar) != 4:
        raise ValueError(f"4 konvolüsyon bekleniyordu, bulunan: {[k for k, _ in agirliklar]}")
    with torch.no_grad():
        for katman, (_, w), (_, b) in zip(hedefler, agirliklar, sapmalar):
            if katman.weight.shape != w.shape:
                raise ValueError(f"şekil uyuşmuyor: {tuple(katman.weight.shape)} ≠ {tuple(w.shape)}")
            katman.weight.copy_(w)
            katman.bias.copy_(b)


def hazir_ogretmen(onbellek: Path = Path("onbellek")) -> PDNKucuk:
    """anomalib'in yayımladığı, ImageNet üzerinde damıtılmış PDN-S öğretmen ağırlıklarını indirir ve yükler.

    Kaynak: anomalib (Apache-2.0) GitHub sürümü "efficientad_pretrained_weights".
    """
    onbellek.mkdir(parents=True, exist_ok=True)
    bulunan = sorted(onbellek.rglob("*teacher_small*.pth"))
    if not bulunan:
        print(f"Öğretmen ağırlıkları indiriliyor: {OGRETMEN_ADRESI}")
        with urllib.request.urlopen(OGRETMEN_ADRESI, timeout=120) as yanit:
            zipfile.ZipFile(io.BytesIO(yanit.read())).extractall(onbellek)
        bulunan = sorted(onbellek.rglob("*teacher_small*.pth"))
    if not bulunan:
        raise FileNotFoundError("zip içinde *teacher_small*.pth bulunamadı")
    ogretmen = PDNKucuk()
    agirliklari_yukle(ogretmen, torch.load(bulunan[0], map_location="cpu"))
    return ogretmen.eval()
