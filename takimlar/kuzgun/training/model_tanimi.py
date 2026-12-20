"""SismoNet-Lite: 3 eksenli ivmeden kare başına gürültü / P / S olasılığı üreten tam evrişimli ağ.

Girdi  [1, 3, 1, 3000]  (30 s, 100 Hz; ön işleme src/kuzgun_sismo/onislem.py)
Çıktı  [1, 3, 1, 375]   (80 ms'lik kareler için logit; softmax CPU'da)

TIDL (C7x/MMA) kısıtlarına göre tasarlandı:
- 1B evrişim, yüksekliği 1 olan 2B evrişim olarak yazılır (Conv 1xK, K tek ve <= 7).
- Adım (stride) ve genişleme (dilation) iki eksende eşittir: (2, 2) ve (2, 2); yükseklik 1 olduğu için
  yükseklik ekseninde etkisizdir.
- Yalnızca Conv, Relu ve Add kullanılır; BatchNorm dışa aktarımdan önce evrişime katlanır.
- LSTM/GRU, Softmax, dinamik boyut yok; toplu iş (batch) = 1.
"""

from __future__ import annotations

import torch
from torch import nn


class ConvBN(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, adim: int = 1, genisleme: int = 1, relu: bool = True):
        super().__init__()
        dolgu = (k // 2) * genisleme
        self.conv = nn.Conv2d(cin, cout, (1, k), stride=(adim, adim), padding=(0, dolgu),
                              dilation=(genisleme, genisleme), bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True) if relu else nn.Identity()
        self.katlandi = False

    def forward(self, x):
        x = self.conv(x)
        if not self.katlandi:
            x = self.bn(x)
        return self.relu(x)

    @torch.no_grad()
    def katla(self) -> None:
        """BatchNorm'u evrişim ağırlık ve sapmasına katlar (dışa aktarım için)."""
        if self.katlandi:
            return
        bn, conv = self.bn, self.conv
        olcek = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        yeni = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                         conv.dilation, bias=True)
        yeni.weight.copy_(conv.weight * olcek[:, None, None, None])
        yeni.bias.copy_(bn.bias - bn.running_mean * olcek)
        self.conv = yeni
        self.bn = nn.Identity()
        self.katlandi = True


class Bulaniklastir(nn.Module):
    """Sabit [1, 2, 1]/4 alçak geçiren süzgeç, kanal başına (derinlemesine evrişim, adım 1).

    2 adımlı evrişimden önce konur (blur-pool, Zhang 2019): alt örneklemede örtüşmeyi (aliasing) azaltır,
    böylece girdi bir örnek kayınca çıktının değişmesi azalır. Ağırlıklar öğrenilmez.
    """

    def __init__(self, c: int):
        super().__init__()
        cekirdek = torch.tensor([1.0, 2.0, 1.0]) / 4.0
        self.register_buffer("w", cekirdek.view(1, 1, 1, 3).repeat(c, 1, 1, 1))
        self.c = c

    def forward(self, x):
        return nn.functional.conv2d(x, self.w, padding=(0, 1), groups=self.c)


class ArtikBlok(nn.Module):
    def __init__(self, c: int, k: int = 5, genisleme: int = 1):
        super().__init__()
        self.a = ConvBN(c, c, k, genisleme=genisleme)
        self.b = ConvBN(c, c, k, genisleme=genisleme, relu=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.b(self.a(x)))


class SismoNetLite(nn.Module):
    def __init__(self, kanallar=(16, 24, 32, 64), baglam_genisleme: int = 2, sinif: int = 3, bulanik: bool = False):
        super().__init__()
        c0, c1, c2, c3 = kanallar

        def once(c):  # 2 adımlı evrişimden önce (yalnız "bulanik" varyantında)
            return [Bulaniklastir(c)] if bulanik else []

        self.govde = nn.Sequential(
            ConvBN(3, c0, 7),
            *once(c0), ConvBN(c0, c1, 7, adim=2), ArtikBlok(c1, 5),
            *once(c1), ConvBN(c1, c2, 5, adim=2), ArtikBlok(c2, 5),
            *once(c2), ConvBN(c2, c3, 5, adim=2), ArtikBlok(c3, 5), ArtikBlok(c3, 5),
            ArtikBlok(c3, 5, genisleme=baglam_genisleme), ArtikBlok(c3, 5, genisleme=baglam_genisleme),
        )
        self.bas = nn.Conv2d(c3, sinif, (1, 1))

    def forward(self, x):
        return self.bas(self.govde(x))

    def katla(self) -> "SismoNetLite":
        for m in self.modules():
            if isinstance(m, ConvBN):
                m.katla()
        return self


def model_olustur(varyant: str = "tam") -> SismoNetLite:
    if varyant == "tam":
        return SismoNetLite()
    if varyant == "genislemesiz":      # TIDL genişlemeli evrişimi desteklemezse
        return SismoNetLite(baglam_genisleme=1)
    if varyant == "bulanik":           # kaydırmaya dayanıklı aday 1 (training/README, "Planlanan deney")
        return SismoNetLite(bulanik=True)
    raise ValueError(f"bilinmeyen varyant: {varyant}")


def mac_sayisi(model: nn.Module, girdi=(1, 3, 1, 3000)) -> int:
    toplam = 0

    def kanca(m, _g, cikti):
        nonlocal toplam
        if isinstance(m, nn.Conv2d):
            kh, kw = m.kernel_size
            toplam += cikti.numel() * (m.in_channels // m.groups) * kh * kw

    kancalar = [m.register_forward_hook(kanca) for m in model.modules() if isinstance(m, nn.Conv2d)]
    with torch.no_grad():
        model.eval()(torch.zeros(girdi))
    for k in kancalar:
        k.remove()
    return toplam


if __name__ == "__main__":
    for v in ("tam", "genislemesiz", "bulanik"):
        m = model_olustur(v)
        print(v, "parametre:", sum(p.numel() for p in m.parameters()), "MAC:", mac_sayisi(m),
              "çıktı:", tuple(m.eval()(torch.zeros(1, 3, 1, 3000)).shape))
