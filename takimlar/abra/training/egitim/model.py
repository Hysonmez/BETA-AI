"""Engelsiz Rota ağı: MobileNetV2 omurga + FPN + iki baş (segmentasyon, göreli ters derinlik).

TIDL uyumu için yalnızca Conv, BatchNorm (derlemede Conv'a katlanır), ReLU, Add ve
2'nin katı Resize kullanılır. ReLU6, TIDL'de sorun çıkarmasın diye ReLU ile değiştirilir.
Girdi yüksekliği ve genişliği 32'nin katı olmalı (ör. 320x512).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


def relu6_yerine_relu(modul):
    for ad, cocuk in modul.named_children():
        if isinstance(cocuk, nn.ReLU6):
            setattr(modul, ad, nn.ReLU(inplace=True))
        else:
            relu6_yerine_relu(cocuk)


def cbr(giris, cikis, k=3):
    return nn.Sequential(
        nn.Conv2d(giris, cikis, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(cikis),
        nn.ReLU(inplace=True),
    )


def iki_kat_buyut(x):
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


class ZeminGozuNet(nn.Module):
    def __init__(self, sinif_sayisi=8, fpn_kanal=96, on_egitimli=True):
        super().__init__()
        agirlik = MobileNet_V2_Weights.IMAGENET1K_V2 if on_egitimli else None
        ozellik = mobilenet_v2(weights=agirlik).features
        relu6_yerine_relu(ozellik)
        # MobileNetV2 katmanları: [0:4] adım 4 (24 kanal), [4:7] adım 8 (32),
        # [7:14] adım 16 (96), [14:18] adım 32 (320). Son 1x1 (1280 kanal) kullanılmıyor.
        self.c2 = ozellik[0:4]
        self.c3 = ozellik[4:7]
        self.c4 = ozellik[7:14]
        self.c5 = ozellik[14:18]

        k = fpn_kanal
        self.yan5 = cbr(320, k, 1)
        self.yan4 = cbr(96, k, 1)
        self.yan3 = cbr(32, k, 1)
        self.yan2 = cbr(24, k, 1)
        self.duz4 = cbr(k, k)
        self.duz3 = cbr(k, k)
        self.duz2 = cbr(k, k)

        self.seg_bas = nn.Sequential(cbr(k, k), nn.Conv2d(k, sinif_sayisi, 1))
        # Derinlik başı göreli ters derinlik verir (ölçek ve kayma belirsiz). Metreye çevirme
        # kartta kamera yüksekliği ve IMU ile yapılacak.
        self.der_bas = nn.Sequential(cbr(k, k), nn.Conv2d(k, 1, 1))

    def omurga_parametreleri(self):
        for m in (self.c2, self.c3, self.c4, self.c5):
            yield from m.parameters()

    def forward(self, x):
        c2 = self.c2(x)
        c3 = self.c3(c2)
        c4 = self.c4(c3)
        c5 = self.c5(c4)

        p5 = self.yan5(c5)
        p4 = self.duz4(self.yan4(c4) + iki_kat_buyut(p5))
        p3 = self.duz3(self.yan3(c3) + iki_kat_buyut(p4))
        p2 = self.duz2(self.yan2(c2) + iki_kat_buyut(p3))

        seg = F.interpolate(self.seg_bas(p2), scale_factor=4, mode="bilinear", align_corners=False)
        der = F.interpolate(self.der_bas(p2), scale_factor=4, mode="bilinear", align_corners=False)
        return seg, der


class DisariAktarim(nn.Module):
    """Kart için: argmax ağın içinde, çıktı sınıf haritası + ters derinlik."""

    def __init__(self, ag):
        super().__init__()
        self.ag = ag

    def forward(self, x):
        seg, der = self.ag(x)
        return torch.argmax(seg, dim=1, keepdim=True), der
