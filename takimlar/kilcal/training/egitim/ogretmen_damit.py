"""Öğretmen PDN damıtması: WideResNet-101 (torchvision, ImageNet ağırlıkları) özelliklerinden PDN'e.

Özgün yöntem (EfficientAD §3.1, nelson1425/EfficientAD pretraining.py): ImageNet görüntüleri, 512 girişte WRN-101
layer2+layer3 özellikleri, 3x3 yerel ortalama, kanal boyutunda 384'e indirme, kanal başına normalizasyon;
PDN 256 girişte bu 64x64x384 haritayı MSE ile taklit eder.

Bu projede veri: VisA'nın 12 kategorisinin YALNIZ eğitim (split=train) normalleri. Gerekçe:
ImageNet ~150 GB ve kullanım koşulları "yalnız araştırma"; VisA CC BY 4.0 ve zaten indirilmiş. PCB test
görüntüleri öğretmene hiç gösterilmez.

    python ogretmen_damit.py --veri /veri/visa --cikti ciktilar/ogretmen --adim 20000 --batch 16
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision import transforms as T

from modeller import GIRIS, IMAGENET_ORT, IMAGENET_STD, KANAL, pdn_kucuk
from veri import TUM_KATEGORILER, satirlar, sonsuz


class Cikarici(torch.nn.Module):
    """WRN-101 layer2 (512 kanal, 1/8) + layer3 (1024 kanal, 1/16 -> 1/8'e büyütülür) -> 384 kanal."""

    def __init__(self, agirlikli: bool = True):
        super().__init__()
        w = models.wide_resnet101_2(weights=models.Wide_ResNet101_2_Weights.IMAGENET1K_V1 if agirlikli else None)
        self.govde = torch.nn.Sequential(w.conv1, w.bn1, w.relu, w.maxpool, w.layer1)
        self.l2, self.l3 = w.layer2, w.layer3
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        f2 = self.l2(self.govde(x))
        f3 = self.l3(f2)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([F.avg_pool2d(f2, 3, 1, 1), F.avg_pool2d(f3, 3, 1, 1)], 1)       # 1536
        b, c, h, w_ = f.shape
        f = f.permute(0, 2, 3, 1).reshape(-1, 1, c)
        f = F.adaptive_avg_pool1d(f, KANAL)                                             # 1536 -> 384
        return f.reshape(b, h, w_, KANAL).permute(0, 3, 1, 2)


class DamitmaVerisi(Dataset):
    def __init__(self, kok, satir_listesi):
        self.kok, self.s = Path(kok), satir_listesi
        norm = T.Normalize(IMAGENET_ORT, IMAGENET_STD)
        self.ortak = T.Compose([T.RandomResizedCrop(2 * GIRIS, scale=(0.5, 1.0)), T.RandomHorizontalFlip(),
                                T.RandomVerticalFlip(), T.RandomGrayscale(0.1)])
        self.buyuk = T.Compose([T.ToTensor(), norm])                       # 512 -> çıkarıcı
        self.kucuk = T.Compose([T.Resize(GIRIS), T.ToTensor(), norm])      # 256 -> PDN

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        img = self.ortak(Image.open(self.kok / self.s[i]["image"]).convert("RGB"))
        return self.buyuk(img), self.kucuk(img)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--veri", type=Path, required=True)
    a.add_argument("--cikti", type=Path, required=True)
    a.add_argument("--adim", type=int, default=20000)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--isci", type=int, default=4)
    a.add_argument("--norm-ornek", type=int, default=2000, help="kanal ort/std için görüntü sayısı")
    a.add_argument("--dolgu", type=int, default=1)
    a.add_argument("--en-cok-goruntu", type=int, default=0, help="duman testi için alt küme (0=hepsi)")
    a.add_argument("--tohum", type=int, default=0)
    a.add_argument("--agirliksiz", action="store_true", help="yalnız duman testi: WRN ağırlığı indirmeden")
    a.add_argument("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu")
    o = a.parse_args()
    torch.manual_seed(o.tohum); random.seed(o.tohum)
    o.cikti.mkdir(parents=True, exist_ok=True)

    s = satirlar(o.veri, TUM_KATEGORILER, bolum="train", etiket="normal")
    s = [r for r in s if (o.veri / r["image"]).exists()]
    if o.en_cok_goruntu:
        random.Random(o.tohum).shuffle(s); s = s[: o.en_cok_goruntu]
    print(f"damıtma görüntüsü: {len(s)}")
    veri = DamitmaVerisi(o.veri, s)
    yuk = DataLoader(veri, batch_size=o.batch, shuffle=True, num_workers=o.isci, drop_last=len(s) >= o.batch)
    cik = Cikarici(not o.agirliksiz).to(o.cihaz)

    # 1) çıkarıcı özelliklerinin kanal başına ortalama/std'si
    toplam, kare, n = 0.0, 0.0, 0
    for i, (b, _) in enumerate(yuk):
        f = cik(b.to(o.cihaz))
        toplam = toplam + f.sum((0, 2, 3)); kare = kare + (f ** 2).sum((0, 2, 3)); n += f.numel() // KANAL
        if (i + 1) * o.batch >= o.norm_ornek:
            break
    ort = toplam / n
    std = (kare / n - ort ** 2).clamp_min(1e-8).sqrt()

    # 2) PDN damıtma
    pdn = pdn_kucuk(KANAL, dolgu=bool(o.dolgu)).to(o.cihaz).train()
    opt = torch.optim.Adam(pdn.parameters(), lr=1e-4, weight_decay=1e-5)
    akis = sonsuz(yuk)
    t0, gunluk = time.time(), []
    for adim in range(1, o.adim + 1):
        b, k = next(akis)
        hedef = (cik(b.to(o.cihaz)) - ort.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)
        tahmin = pdn(k.to(o.cihaz))
        if tahmin.shape[-1] != hedef.shape[-1]:   # dolgusuz PDN 56x56: hedef ortadan kırpılır
            p = (hedef.shape[-1] - tahmin.shape[-1]) // 2
            hedef = hedef[..., p:p + tahmin.shape[-2], p:p + tahmin.shape[-1]]
        kayip = F.mse_loss(tahmin, hedef)
        opt.zero_grad(); kayip.backward(); opt.step()
        if adim % max(1, o.adim // 50) == 0 or adim == o.adim:
            gunluk.append({"adim": adim, "kayip": kayip.item(), "sn": round(time.time() - t0, 1)})
            print(gunluk[-1], flush=True)
    torch.save(pdn.state_dict(), o.cikti / "ogretmen_pdn_s.pth")
    (o.cikti / "ogretmen_gunluk.json").write_text(json.dumps(
        {"ayarlar": {k: str(v) for k, v in vars(o).items()}, "goruntu": len(s), "gunluk": gunluk}, indent=1))


if __name__ == "__main__":
    main()
