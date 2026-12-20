"""Tel (iletken) segmentasyonu: MobileNetV2 omurgalı küçük bir UNet; TIDL'e tam uyumlu işlemlerle.

- Omurga: torchvision MobileNetV2 (ImageNet), ReLU6 yerine ReLU (8 bit nicemlemede daha kararlı; TI'nin
  "lite" modelleriyle aynı tercih).
- Kod çözücü: 2x en yakın komşu büyütme + atlama bağlantısı birleştirme + 3x3 evrişim. Çıkış 1/2 çözünürlükte
  tek kanal (tel olasılığı, logit).
- Giriş: BGR, 0-255 (kartta kare doğrudan verilir). Ortalama/sapma düzeltmesi ve BGR->RGB dönüşümü sabit
  ağırlıklı 1x1 evrişimdir; ayrı işlem gerekmez.
- Veri: ttpla_akis.py çıktısı (1280 genişlik). Bölme video önekine göre (ör. "04_", "1000_"), sızıntı yok.
- Kayıp: BCE (pozitif ağırlıklı) + Dice; teller piksellerin ~%2'si.

  python3 tel_egit.py --veri /root/hattat/ttpla --cikis /root/hattat/tel --tur 25
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

GIRIS_W, GIRIS_H = 1280, 736   # kartta: 1920x1080 kare 1280x720'ye küçültülür, alttan 16 satır dolgu
KIRPMA_W, KIRPMA_H = 640, 352


def cbr(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True))


class TelUNet(nn.Module):
    def __init__(self, onegitimli=True):
        super().__init__()
        agirlik = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1 if onegitimli else None
        oz = torchvision.models.mobilenet_v2(weights=agirlik).features
        for m in oz.modules():  # ReLU6 -> ReLU
            for ad, alt in m.named_children():
                if isinstance(alt, nn.ReLU6):
                    setattr(m, ad, nn.ReLU(inplace=True))
        self.d2, self.d4, self.d8, self.d16, self.d32 = oz[:2], oz[2:4], oz[4:7], oz[7:14], oz[14:18]
        # sabit giriş düzeltmesi: BGR 0-255 -> RGB, ImageNet ortalama/sapma
        self.norm = nn.Conv2d(3, 3, 1, bias=True)
        ort, sap = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
        w = torch.zeros(3, 3, 1, 1)
        for c in range(3):
            w[c, 2 - c, 0, 0] = 1.0 / (255.0 * sap[c])
        self.norm.weight.data.copy_(w)
        self.norm.bias.data.copy_(-ort / sap)
        self.norm.requires_grad_(False)
        self.b32 = cbr(320, 96, 1)
        self.u16 = cbr(96 + 96, 96)
        self.u8 = cbr(96 + 32, 64)
        self.u4 = cbr(64 + 24, 32)
        self.u2 = cbr(32 + 16, 24)
        self.bas = nn.Conv2d(24, 1, 1)
        self.buyut = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x):
        x = self.norm(x)
        s2 = self.d2(x)
        s4 = self.d4(s2)
        s8 = self.d8(s4)
        s16 = self.d16(s8)
        s32 = self.b32(self.d32(s16))
        y = self.u16(torch.cat([self.buyut(s32), s16], 1))
        y = self.u8(torch.cat([self.buyut(y), s8], 1))
        y = self.u4(torch.cat([self.buyut(y), s4], 1))
        y = self.u2(torch.cat([self.buyut(y), s2], 1))
        return self.bas(y)  # 1/2 çözünürlük, logit


class TelVeri(torch.utils.data.Dataset):
    def __init__(self, ornekler, egitim):
        self.ornekler, self.egitim = ornekler, egitim

    def __len__(self):
        return len(self.ornekler)

    def __getitem__(self, i):
        g, m = self.ornekler[i]
        img = cv2.imread(str(g))
        maske = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE)
        h, w = maske.shape
        if self.egitim:
            # tel içeren bölgeye ağırlık ver: yarı olasılıkla bir tel pikselinin çevresinden kırp
            ys, xs = np.nonzero(maske)
            if len(xs) and random.random() < 0.7:
                j = random.randrange(len(xs))
                x0 = int(np.clip(xs[j] - KIRPMA_W // 2 + random.randint(-200, 200), 0, w - KIRPMA_W))
                y0 = int(np.clip(ys[j] - KIRPMA_H // 2 + random.randint(-100, 100), 0, h - KIRPMA_H))
            else:
                x0, y0 = random.randint(0, w - KIRPMA_W), random.randint(0, h - KIRPMA_H)
            img, maske = img[y0:y0 + KIRPMA_H, x0:x0 + KIRPMA_W], maske[y0:y0 + KIRPMA_H, x0:x0 + KIRPMA_W]
            if random.random() < 0.5:
                img, maske = img[:, ::-1], maske[:, ::-1]
            img = img.astype(np.float32) * random.uniform(0.75, 1.25) + random.uniform(-25, 25)
            img = np.clip(img, 0, 255)
        else:
            img = np.pad(img, ((0, GIRIS_H - h), (0, 0), (0, 0)), constant_values=114).astype(np.float32)
            maske = np.pad(maske, ((0, GIRIS_H - h), (0, 0)))
        # hedef 1/2 çözünürlükte; ince teller kaybolmasın diye 2x2 bloğun en büyüğü alınır
        maske = np.ascontiguousarray(maske)
        hedef = maske.reshape(maske.shape[0] // 2, 2, maske.shape[1] // 2, 2).max(axis=(1, 3))
        return (torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
                torch.from_numpy(hedef.astype(np.float32))[None])


def kayip(logit, hedef):
    bce = F.binary_cross_entropy_with_logits(logit, hedef, pos_weight=torch.tensor(4.0))
    p = torch.sigmoid(logit)
    dice = 1 - (2 * (p * hedef).sum() + 1) / (p.sum() + hedef.sum() + 1)
    return bce + dice


@torch.no_grad()
def degerlendir(model, yukleyici):
    model.eval()
    kes = birl = 0.0
    for x, y in yukleyici:
        p = torch.sigmoid(model(x)) > 0.5
        y = y > 0.5
        kes += (p & y).sum().item()
        birl += (p | y).sum().item()
    model.train()
    return kes / max(birl, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default="/root/hattat/ttpla")
    ap.add_argument("--cikis", default="/root/hattat/tel")
    ap.add_argument("--tur", type=int, default=25)
    ap.add_argument("--yigin", type=int, default=8)
    ap.add_argument("--oran", type=float, default=5e-4)
    ap.add_argument("--baslangic", default=None, help="kaldığı yerden sürdürmek için ağırlık dosyası (.pth)")
    a = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    cikis = Path(a.cikis)
    cikis.mkdir(parents=True, exist_ok=True)

    veri = Path(a.veri)
    ornekler = [(g, veri / "maskeler" / f"{g.stem}.png") for g in sorted((veri / "goruntuler").glob("*.jpg"))
                if (veri / "maskeler" / f"{g.stem}.png").exists()]
    onekler = sorted({g.stem.split("_")[0] for g, _ in ornekler})
    random.Random(0).shuffle(onekler)
    dogrulama_onek = set(onekler[:max(1, len(onekler) // 10)])
    egitim = [o for o in ornekler if o[0].stem.split("_")[0] not in dogrulama_onek]
    dogrulama = [o for o in ornekler if o[0].stem.split("_")[0] in dogrulama_onek]
    print(f"eğitim {len(egitim)}, doğrulama {len(dogrulama)} görüntü; doğrulama önekleri {sorted(dogrulama_onek)}",
          flush=True)
    (cikis / "bolme.json").write_text(json.dumps({"dogrulama_onekleri": sorted(dogrulama_onek)}, indent=1))

    ey = torch.utils.data.DataLoader(TelVeri(egitim, True), batch_size=a.yigin, shuffle=True, num_workers=4,
                                     drop_last=True, persistent_workers=True)
    dy = torch.utils.data.DataLoader(TelVeri(dogrulama, False), batch_size=2, num_workers=2)
    model = TelUNet()
    if a.baslangic:
        model.load_state_dict(torch.load(a.baslangic, map_location="cpu"))
        print("başlangıç ağırlığı:", a.baslangic, flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.oran, weight_decay=1e-4)
    adim_toplam = a.tur * len(ey)
    zamanlayici = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * s / adim_toplam)))
    en_iyi = -1.0
    for tur in range(a.tur):
        bas = time.time()
        toplam = 0.0
        for x, y in ey:
            k = kayip(model(x), y)
            opt.zero_grad()
            k.backward()
            opt.step()
            zamanlayici.step()
            toplam += k.item()
        iou = degerlendir(model, dy)
        print(f"tur {tur + 1}/{a.tur} kayıp {toplam / len(ey):.4f} doğrulama tel IoU {iou:.4f} "
              f"({time.time() - bas:.0f} sn)", flush=True)
        if iou > en_iyi:
            en_iyi = iou
            torch.save(model.state_dict(), cikis / "tel_en_iyi.pth")
    print(f"en iyi doğrulama tel IoU {en_iyi:.4f}", flush=True)

    model.load_state_dict(torch.load(cikis / "tel_en_iyi.pth"))
    model.eval()
    onnx_aktar(model, cikis / "tel.onnx")
    print("ONNX:", cikis / "tel.onnx", flush=True)


def onnx_aktar(model, yol):
    """TIDL içe aktarıcısı her ara tensörün boyutunu ister ("Unknown input dimension"): sabitler katlanır
    ve boyutlar onnxsim ile yazılır."""
    import onnx
    import onnxsim
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 3, GIRIS_H, GIRIS_W), str(yol), opset_version=11,
                      input_names=["input"], output_names=["tel"])
    sade, tamam = onnxsim.simplify(onnx.load(str(yol)))
    if not tamam:
        raise RuntimeError("onnxsim doğrulaması başarısız")
    onnx.save(sade, str(yol))


if __name__ == "__main__":
    main()
