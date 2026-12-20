"""Hazır COCO modellerinin val üzerindeki AP50 değerlerini ince ayar öncesinde ölçer. TI dışındaki modeller için YOLOX deposu PYTHONPATH'te olmalı."""
import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from degerlendir_ablasyon import olcum, rapor
from ince_ayar import Dogrulama
from ogretmen import son, yukle
from ortak import topla
from ti_modeli import ARAC, DOSYA, kur


class Siniflar(nn.Module):
    def forward(self, x):
        return torch.cat((x[:, :1], x[:, ARAC].amax(1, keepdim=True)), 1)


def goster(ad, kip, sonuc):
    print(ad, kip, {k: round(v["AP50"], 4) for k, v in sonuc.items()}, flush=True)


@torch.inference_mode()
def olc(a):
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    val = DataLoader(Dogrulama(a.val), batch_size=a.parti, num_workers=a.isci, collate_fn=topla)
    if a.ti or not a.yolox:
        ag = kur(a.ti or DOSYA).to(cihaz)
        goster("ti_s", "ortalama", olcum(ag, None, val, cihaz))
        for i, (w, b) in enumerate(ag.coco):
            kat = nn.Conv2d(w.shape[1], len(b), 1)
            kat.weight.copy_(w)
            kat.bias.copy_(b)
            ag.head.cls_preds[i] = nn.Sequential(kat, Siniflar()).to(cihaz)
        goster("ti_s", "en yüksek", olcum(ag, None, val, cihaz))
    for yol in a.yolox:
        ad = yol.stem.replace("_", "-")
        ag = yukle(ad, yol, cihaz)
        for gamma in (False, True):
            sonuc = []
            for x, _, y in val:
                x = x.to(cihaz).flip(1).float()  # YOLOX için BGR [0, 255].
                if gamma:
                    ort = (x/255).mean((1, 2, 3)).clamp(.02, .9)
                    us = (math.log(.4)/ort.log()).clamp(.4, 1)
                    x = 255*(x/255).pow(us[:, None, None, None])
                with torch.autocast(cihaz, enabled=cihaz == "cuda"):
                    tahmin = ag(x)
                sonuc.extend((e, son(t)) for e, t in zip(y, tahmin.float()))
            goster(ad, "gamma" if gamma else "ham", rapor(sonuc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("val", type=Path, help="Doğrulama dizini")
    p.add_argument("--ti", type=Path, help=f"TI ağırlıkları (varsayılan {DOSYA})")
    p.add_argument("--yolox", type=Path, nargs="+", default=[], help="yolox_tiny.pth yolox_s.pth yolox_m.pth yolox_x.pth")
    p.add_argument("--parti", type=int, default=16)
    p.add_argument("--isci", type=int, default=6)
    olc(p.parse_args())
