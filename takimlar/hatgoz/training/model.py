#!/usr/bin/env python3
"""
DeepLabV3+ (lite) / MobileNetV2 omurga, TIDL uyumlu islemlerle.

TIDL kisitlari gozetildi:
  - Yukselticiler yalniz bilinear Resize.  ConvTranspose yok,
    DepthToSpace / pixel shuffle yok (AM67A'da ikisi de sorunlu).
  - ASPP'nin global havuzlama dali YOK.  O dal 1x1'e dusup geri
    buyuduyu icin bazi TIDL surumlerinde grafi boluyor.
  - Yalnizca Conv, BatchNorm, ReLU/ReLU6 (Clip), Concat, Resize.
  - Genisletilmis (dilated) konvolusyon TIDL'da destekleniyor;
    cikti adimini 32 yerine 16 yapmak icin kullaniliyor.

Amac tek subgraph: derleme logunda "subgraph 1" ve tum dugumlerin
offload edildigi gorulmeli.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

# MobileNetV2 features icinde adim noktalari
IDX_DUSUK = 3          # /4   24 kanal
IDX_SON = 19           # /32 (ya da dilate edilirse /16)  1280 kanal
KANAL_DUSUK = 24
KANAL_YUKSEK = 1280


def _ayrilabilir(gir, cik, dilation=1):
    """Derinlik bazli ayrilabilir 3x3 + 1x1."""
    p = dilation
    return nn.Sequential(
        nn.Conv2d(gir, gir, 3, padding=p, dilation=dilation, groups=gir, bias=False),
        nn.BatchNorm2d(gir),
        nn.ReLU(inplace=True),
        nn.Conv2d(gir, cik, 1, bias=False),
        nn.BatchNorm2d(cik),
        nn.ReLU(inplace=True),
    )


def _os16(features):
    """Son asamayi dilate ederek cikti adimini 32'den 16'ya dusurur."""
    for i in range(14, len(features)):
        for m in features[i].modules():
            if isinstance(m, nn.Conv2d):
                if m.stride == (2, 2):
                    m.stride = (1, 1)
                if m.kernel_size == (3, 3):
                    m.dilation = (2, 2)
                    m.padding = (2, 2)


class ASPPLite(nn.Module):
    def __init__(self, gir=KANAL_YUKSEK, cik=256, oranlar=(6, 12, 18)):
        super().__init__()
        self.b0 = nn.Sequential(
            nn.Conv2d(gir, cik, 1, bias=False),
            nn.BatchNorm2d(cik), nn.ReLU(inplace=True))
        self.dallar = nn.ModuleList(
            [_ayrilabilir(gir, cik, dilation=o) for o in oranlar])
        self.birlestir = nn.Sequential(
            nn.Conv2d(cik * (1 + len(oranlar)), cik, 1, bias=False),
            nn.BatchNorm2d(cik), nn.ReLU(inplace=True))

    def forward(self, x):
        y = [self.b0(x)] + [d(x) for d in self.dallar]
        return self.birlestir(torch.cat(y, dim=1))


class DeepLabV3PlusLite(nn.Module):
    def __init__(self, sinif_sayisi=2, cikti_adimi=16, on_egitimli=True):
        super().__init__()
        agirlik = MobileNet_V2_Weights.IMAGENET1K_V1 if on_egitimli else None
        omurga = mobilenet_v2(weights=agirlik).features
        if cikti_adimi == 16:
            _os16(omurga)
            oranlar = (6, 12, 18)
        else:
            oranlar = (3, 6, 9)
        self.on = omurga[:IDX_DUSUK + 1]        # -> /4
        self.arka = omurga[IDX_DUSUK + 1:IDX_SON]

        self.aspp = ASPPLite(KANAL_YUKSEK, 256, oranlar)
        self.dusuk_proj = nn.Sequential(
            nn.Conv2d(KANAL_DUSUK, 48, 1, bias=False),
            nn.BatchNorm2d(48), nn.ReLU(inplace=True))
        self.kaynastir = nn.Sequential(
            _ayrilabilir(256 + 48, 256),
            _ayrilabilir(256, 256),
        )
        self.sinif = nn.Conv2d(256, sinif_sayisi, 1)

    def forward(self, x):
        girdi_boyut = x.shape[-2:]
        dusuk = self.on(x)                      # /4
        yuksek = self.arka(dusuk)               # /16 ya da /32
        y = self.aspp(yuksek)
        y = F.interpolate(y, size=dusuk.shape[-2:],
                          mode="bilinear", align_corners=False)
        y = torch.cat([y, self.dusuk_proj(dusuk)], dim=1)
        y = self.kaynastir(y)
        y = self.sinif(y)
        # ham logit; argmax ve softmax disarida, grafa girmiyor
        return F.interpolate(y, size=girdi_boyut,
                             mode="bilinear", align_corners=False)


def model_kur(sinif_sayisi=2, cikti_adimi=16, on_egitimli=True):
    return DeepLabV3PlusLite(sinif_sayisi, cikti_adimi, on_egitimli)


if __name__ == "__main__":
    for os_ in (16, 32):
        m = model_kur(cikti_adimi=os_, on_egitimli=False).eval()
        x = torch.randn(1, 3, 512, 512)
        with torch.no_grad():
            y = m(x)
        p = sum(q.numel() for q in m.parameters()) / 1e6
        print(f"cikti_adimi={os_:2d}   cikti={tuple(y.shape)}   parametre={p:.2f}M")
