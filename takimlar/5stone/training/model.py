"""MobileNetV2 gövdeli U-Net. Karttaki hızlandırıcı için yalnızca basit katmanlar:
Conv, BatchNorm, ReLU, 2x büyütme, birleştirme."""
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
from ortak import SINIFLAR


def relu6_degistir(m):
    for ad, alt in m.named_children():
        if isinstance(alt, nn.ReLU6):
            setattr(m, ad, nn.ReLU(inplace=True))
        else:
            relu6_degistir(alt)


def blok(g, c):
    return nn.Sequential(
        nn.Conv2d(g, g, 3, padding=1, groups=g, bias=False), nn.BatchNorm2d(g), nn.ReLU(inplace=True),
        nn.Conv2d(g, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, on_egitimli=True):
        super().__init__()
        g = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2 if on_egitimli else None).features
        relu6_degistir(g)
        # çıkışlar: 1/2, 1/4, 1/8, 1/16, 1/32
        self.k = nn.ModuleList([g[:2], g[2:4], g[4:7], g[7:14], g[14:18]])
        kanal, cikis = [16, 24, 32, 96, 320], [128, 64, 48, 32]
        self.b, giris = nn.ModuleList(), kanal[-1]
        for atla, c in zip(kanal[-2::-1], cikis):
            self.b.append(blok(giris + atla, c))
            giris = c
        self.son = nn.Conv2d(giris, len(SINIFLAR), 1)

    @staticmethod
    def buyut(x):
        return F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)

    def forward(self, x):
        ara = []
        for k in self.k:
            x = k(x)
            ara.append(x)
        for b, atla in zip(self.b, ara[-2::-1]):
            x = b(torch.cat([self.buyut(x), atla], 1))
        return self.buyut(self.son(x))
