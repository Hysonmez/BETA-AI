"""TIDL-dostu hafif öğrenci konumlandırma ağı (Student CNN).

T3-GEM-O1 (TI AM67A C7x + MMA, Edge AI SDK 11.0) hızlandırıcısında tek alt-graf
(%100 NPU offload) hedefi için yalnızca saf Conv2D + BatchNorm + ReLU + MaxPool +
Residual Add + GlobalAveragePool + Linear katmanları kullanılır.

Önemli tasarım kararları:
- LayerNorm, GELU, SiLU, Attention veya dinamik şekil içeren hiçbir katman yoktur.
- L2 normalizasyonu ONNX grafiğinin DIŞINDA (CPU tarafında) uygulanır; böylece
  ReduceL2/Div kaynaklı alt-graf bölünmesi engellenir.
- Aşırı uyumu (overfitting) önlemek için projeksiyon öncesinde yalnızca eğitim
  sırasında aktif olan Dropout(p) kullanılır; eval() / ONNX aktarımında sıfır
  maliyetle grafikten tamamen kalkar.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


YASAK_KATMAN_TURLERI = (
    nn.LayerNorm,
    nn.GELU,
    nn.SiLU,
    nn.MultiheadAttention,
)


class OgrenciKonumlandirmaAgi(nn.Module):
    """224x224 RGB yamadan ham 256 boyutlu görsel özellik vektörü üreten CNN."""

    def __init__(
        self,
        omurga: str = "resnet18",
        vektor_boyutu: int = 256,
        on_egitimli: bool = True,
        projeksiyon_tohumu: int = 42,
        dropout_orani: float = 0.2,
    ) -> None:
        super().__init__()
        self.omurga_adi = omurga
        self.vektor_boyutu = vektor_boyutu

        if omurga == "resnet18":
            agirlik = models.ResNet18_Weights.IMAGENET1K_V1 if on_egitimli else None
            temel = models.resnet18(weights=agirlik)
            ozellik_boyutu = temel.fc.in_features
            temel.fc = nn.Identity()
            self.omurga = temel
        elif omurga == "mobilenet_v2":
            agirlik = models.MobileNet_V2_Weights.IMAGENET1K_V1 if on_egitimli else None
            temel = models.mobilenet_v2(weights=agirlik)
            ozellik_boyutu = temel.last_channel
            self.omurga = nn.Sequential(
                temel.features,
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(1),
            )
        else:
            raise ValueError(f"Desteklenmeyen omurga: {omurga} (seçenekler: resnet18, mobilenet_v2)")

        # Yalnızca train() modunda çalışan regularizasyon; ONNX aktarımında tamamen kaldırılır.
        self.dropout = nn.Dropout(p=dropout_orani) if dropout_orani > 0.0 else nn.Identity()

        # Saf doğrusal projeksiyon: 512 -> 256 (L2 normalizasyon grafik dışında!)
        self.projeksiyon = nn.Linear(ozellik_boyutu, vektor_boyutu, bias=False)

        gen = torch.Generator().manual_seed(projeksiyon_tohumu)
        nn.init.orthogonal_(self.projeksiyon.weight, generator=gen)

        self._tidl_mimari_denetimi()

    def _tidl_mimari_denetimi(self) -> None:
        for ad, modul in self.named_modules():
            if isinstance(modul, YASAK_KATMAN_TURLERI):
                raise RuntimeError(
                    f"TIDL tek alt-graf kuralı ihlali: '{ad}' ({type(modul).__name__})"
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Giriş: (N, 3, 224, 224) float32 -> Çıkış: (N, vektor_boyutu) ham float32."""
        ozellik = self.omurga(x)
        ozellik = self.dropout(ozellik)
        return self.projeksiyon(ozellik)


def model_olustur(
    omurga: str = "resnet18",
    vektor_boyutu: int = 256,
    on_egitimli: bool = True,
    kontrol_noktasi: str | None = None,
    dropout_orani: float = 0.0,
) -> OgrenciKonumlandirmaAgi:
    """Öğrenci ağı oluşturur ve isteğe bağlı eğitilmiş ağırlıkları yükler."""
    model = OgrenciKonumlandirmaAgi(
        omurga=omurga,
        vektor_boyutu=vektor_boyutu,
        on_egitimli=on_egitimli and (kontrol_noktasi is None),
        dropout_orani=dropout_orani,
    )
    if kontrol_noktasi:
        durum = torch.load(kontrol_noktasi, map_location="cpu", weights_only=True)
        if isinstance(durum, dict) and "model_state_dict" in durum:
            durum = durum["model_state_dict"]
        model.load_state_dict(durum, strict=True)
    model.eval()
    return model
