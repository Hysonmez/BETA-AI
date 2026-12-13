"""Öğrenci: küçük CNN, TIDL 8-bit dostu katmanlar (Conv+BN+ReLU, depthwise conv, toplama, global ortalama
havuzlama, Linear). Attention, SiLU/GELU, ConvTranspose, Resize, dinamik şekil YOK.
Girdi [N, 1, MEL_SAYISI, KARE_SAYISI] (src/onisleme.girdi), çıktı [N, sınıf] logit (softmax CPU'da)."""
import torch
from torch import nn


def cbr(giris, cikis, k=3, adim=1, grup=1, relu=True):
    katman = [nn.Conv2d(giris, cikis, k, adim, k // 2, groups=grup, bias=False), nn.BatchNorm2d(cikis)]
    return nn.Sequential(*katman, nn.ReLU(inplace=True)) if relu else nn.Sequential(*katman)


class AyrikBlok(nn.Module):
    """Derinlik bazlı ayrık evrişim: dw3x3 (adım) → pw1x1 (genişletme yok). Şekil aynıysa artık bağlantı."""

    def __init__(self, giris, cikis, adim=1):
        super().__init__()
        self.dw = cbr(giris, giris, 3, adim, grup=giris)
        self.pw = cbr(giris, cikis, 1, relu=False)
        self.artik = adim == 1 and giris == cikis
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.pw(self.dw(x))
        return self.relu(y + x if self.artik else y)


class Ogrenci(nn.Module):
    def __init__(self, sinif_sayisi=51, kanallar=(48, 96, 192, 384), tekrar=(1, 2, 2, 1), birakma=0.2):
        super().__init__()
        k0 = kanallar[0]
        katmanlar = [cbr(1, k0 // 2, 3, 2), cbr(k0 // 2, k0, 3, 1)]   # 64x250 → 32x125
        giris = k0
        for i, (k, t) in enumerate(zip(kanallar, tekrar)):
            if i > 0:
                katmanlar.append(AyrikBlok(giris, k, adim=2))           # 16x63 → 8x32 → 4x16
                giris = k
            katmanlar += [AyrikBlok(k, k) for _ in range(t)]
        self.govde = nn.Sequential(*katmanlar)
        self.havuz = nn.AdaptiveAvgPool2d(1)
        self.birakma = nn.Dropout(birakma)
        self.cikis = nn.Linear(giris, sinif_sayisi)

    def forward(self, x):
        x = self.havuz(self.govde(x)).flatten(1)
        return self.cikis(self.birakma(x))


if __name__ == "__main__":
    m = Ogrenci().eval()
    x = torch.zeros(1, 1, 64, 250)
    print("parametre", sum(p.numel() for p in m.parameters()), "çıktı", tuple(m(x).shape))
    carp = 0
    def kanca(mod, g, c):
        global carp
        if isinstance(mod, nn.Conv2d):
            carp += c.numel() * mod.in_channels // mod.groups * mod.kernel_size[0] * mod.kernel_size[1]
        elif isinstance(mod, nn.Linear):
            carp += mod.in_features * mod.out_features
    for mod in m.modules():
        mod.register_forward_hook(kanca)
    m(x)
    print(f"MAC {carp / 1e6:.1f} M")
