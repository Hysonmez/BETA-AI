"""YOLOX'u TIDL (C7x/MMA) dostu "lite" biçime çeviren yamalar.

- Etkinleştirme: SiLU -> ReLU (TIDL'de en verimli).
- Focus (dilimle-birleştir) -> 3x3 adım-2 evrişim gövdesi.
- SPP (5/9/13 max-pool) -> art arda 3x3 max-pool zinciri. 3x3'ün n kez
  uygulanması (2n+1)x(2n+1) pencereye matematiksel olarak eşittir; yani
  5 = 2 kez, 9 = 4 kez, 13 = 6 kez. Ağırlıklar aynen geçerli kalır.
"""
import torch
import torch.nn as nn


class SPPZincir(nn.Module):
    def __init__(self, spp):
        super().__init__()
        self.conv1, self.conv2 = spp.conv1, spp.conv2
        self.havuz = nn.MaxPool2d(3, 1, 1)
        self.adimlar = [(k - 1) // 2 for k in (m.kernel_size for m in spp.m)]

    def forward(self, x):
        x = self.conv1(x)
        cikislar, y, n = [x], x, 0
        for hedef in self.adimlar:
            while n < hedef:
                y = self.havuz(y)
                n += 1
            cikislar.append(y)
        return self.conv2(torch.cat(cikislar, 1))


class EvrisimGovde(nn.Module):
    """Focus'un yerine: 3x3, adım 2 evrişim + BN + ReLU (aynı çıkış boyutu)."""

    def __init__(self, focus):
        super().__init__()
        cikis = focus.conv.conv.out_channels
        self.conv = nn.Conv2d(3, cikis, 3, 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(cikis, eps=1e-3, momentum=0.03)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


def lite_yap(model):
    from yolox.models.network_blocks import Focus, SPPBottleneck
    for ad, m in list(model.named_modules()):
        for cad, c in list(m.named_children()):
            if isinstance(c, Focus):
                setattr(m, cad, EvrisimGovde(c))
            elif isinstance(c, SPPBottleneck):
                setattr(m, cad, SPPZincir(c))
            elif isinstance(c, nn.SiLU):
                setattr(m, cad, nn.ReLU(inplace=True))
    return model


def denetle(model):
    """Lite yapıda yasaklı katman kalmadığını doğrula."""
    from yolox.models.network_blocks import Focus, SPPBottleneck
    kotu = [n for n, m in model.named_modules() if isinstance(m, (Focus, SPPBottleneck, nn.SiLU))]
    assert not kotu, f'lite olmayan katmanlar: {kotu[:5]}'
    for n, m in model.named_modules():
        if isinstance(m, nn.MaxPool2d):
            assert m.kernel_size in (2, 3), f'{n}: max-pool çekirdeği {m.kernel_size}'
