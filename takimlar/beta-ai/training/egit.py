#!/usr/bin/env python3
"""OxiGuard modelini eğitir ve ONNX'e aktarır.

    python egit.py --ucuslar ucus_egitim --cikti ../model/oxiguard.onnx

Eğitim uçuşlarının son %15'i doğrulama için ayrılır (uçuş bazında; aynı uçuştan pencere iki
tarafa da düşmez). Test seti ayrı tohum aralığındaki uçuşlardan `test_seti_yaz.py` ile üretilir.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ozellik import OZNITELIK_SAYISI, PENCERE, model_girdisi  # noqa: E402
from saldiri import SINIFLAR, veri_seti  # noqa: E402


class OxiGuard(nn.Module):
    """Zaman ekseninde 1B evrişim (2B evrişim olarak, çekirdek k×1): TIDL'in desteklediği katmanlar."""

    def __init__(self, c=OZNITELIK_SAYISI, n=len(SINIFLAR)):
        super().__init__()

        def blok(i, o, k):
            return [nn.Conv2d(i, o, (k, 1), padding=(k // 2, 0)), nn.BatchNorm2d(o), nn.ReLU()]

        self.govde = nn.Sequential(
            *blok(c, 48, 5), *blok(48, 48, 5), nn.MaxPool2d((2, 1)),       # 32
            *blok(48, 64, 5), *blok(64, 64, 3), nn.MaxPool2d((2, 1)),      # 16
            *blok(64, 96, 3), *blok(96, 96, 3), nn.MaxPool2d((2, 1)),      # 8
            nn.AvgPool2d((PENCERE // 8, 1)),
        )
        self.bas = nn.Linear(96, n)

    def forward(self, x):
        return self.bas(torch.flatten(self.govde(x), 1))


def makro_f1(y, t, n):
    f1 = []
    for c in range(n):
        tp = np.sum((y == c) & (t == c))
        fp = np.sum((y == c) & (t != c))
        fn = np.sum((y != c) & (t == c))
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1)), f1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ucuslar", type=Path, nargs="+", required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--adet", type=int, default=60000)
    p.add_argument("--tur", type=int, default=30)
    p.add_argument("--tohum", type=int, default=42)
    p.add_argument("--kart", type=Path, help="kartın gerçek sensör kayıtları (kart_servisi.py --kayit, *.npy)")
    p.add_argument("--kart-orani", type=float, default=0.3)
    a = p.parse_args()
    torch.manual_seed(a.tohum)

    dosyalar = sorted(f for d in a.ucuslar for f in d.glob("*.npy"))
    ucuslar = [np.load(f) for f in dosyalar]
    ucuslar = [u for u in ucuslar if len(u) > 200]
    kes = int(len(ucuslar) * 0.85)
    print(f"{len(ucuslar)} uçuş: {kes} eğitim, {len(ucuslar) - kes} doğrulama")

    # Kart kayıtları zamanda bölünür: ilk %80 eğitim, son %20 doğrulama.
    kart_e, kart_d = [], []
    if a.kart:
        for f in sorted(a.kart.glob("*.npy")):
            k = np.load(f)
            b = int(len(k) * 0.8)
            kart_e.append(k[:b])
            kart_d.append(k[b:])
        print(f"{len(kart_e)} kart kaydı ({sum(map(len, kart_e)) / 10:.0f} s eğitim, "
              f"{sum(map(len, kart_d)) / 10:.0f} s doğrulama)")
    Xe, ye = veri_seti(ucuslar[:kes], a.adet, a.tohum, kart_e, a.kart_orani)
    Xd, yd = veri_seti(ucuslar[kes:], a.adet // 8, a.tohum + 1, kart_d, a.kart_orani)
    Xe, Xd = torch.from_numpy(model_girdisi(Xe)), torch.from_numpy(model_girdisi(Xd))
    ye, yd = torch.from_numpy(ye), torch.from_numpy(yd)

    m = OxiGuard()
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.tur * ((len(Xe) + 255) // 256))
    kayip = nn.CrossEntropyLoss(label_smoothing=0.05)
    en_iyi, en_iyi_durum = -1.0, None
    for tur in range(a.tur):
        m.train()
        sira = torch.randperm(len(Xe))
        for i in range(0, len(Xe), 256):
            j = sira[i:i + 256]
            opt.zero_grad()
            l = kayip(m(Xe[j]), ye[j])
            l.backward()
            opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            tahmin = torch.cat([m(Xd[i:i + 1024]).argmax(1) for i in range(0, len(Xd), 1024)]).numpy()
        f1, sinif_f1 = makro_f1(tahmin, yd.numpy(), len(SINIFLAR))
        print(f"tur {tur + 1:2d} kayıp {l.item():.3f} doğrulama makro-F1 {f1:.4f} "
              + " ".join(f"{s}={v:.3f}" for s, v in zip(SINIFLAR, sinif_f1)), flush=True)
        if f1 > en_iyi:
            en_iyi, en_iyi_durum = f1, {k: v.clone() for k, v in m.state_dict().items()}

    m.load_state_dict(en_iyi_durum)
    m.eval()
    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    torch.save(en_iyi_durum, a.cikti.with_suffix(".pt"))
    ornek = torch.zeros(1, OZNITELIK_SAYISI, PENCERE, 1)
    torch.onnx.export(m, ornek, str(a.cikti), input_names=["girdi"], output_names=["logit"],
                      opset_version=13, dynamo=False)
    print(f"en iyi doğrulama makro-F1 {en_iyi:.4f}; ONNX: {a.cikti}")


if __name__ == "__main__":
    main()
