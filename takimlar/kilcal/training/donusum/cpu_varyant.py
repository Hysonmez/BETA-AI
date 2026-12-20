"""Kartın CPU yolu için hafifletilmiş EfficientAD-S ONNX varyantları (yedek yol).

Girdi her zaman cikarim.py'nin verdiği 1x3x256x256 (RGB 0..255); çıkış doğrudan harita (1x1xNxN), yan .json yok.
  --boyut R    : öğretmen/öğrenci girdisi ağ içinde 256 -> R bilinear küçültülür (harita R/4). Kart CPU süresi ~R².
  --yalniz-st  : otokodlayıcı ve öğrencinin AE yarısı atılır, harita = h_st (map_st).
AE varken AE yine 256 girdiyle çalışır (8x8 darboğaz için), 64x64 çıkışı R/4'e küçültülür.

    python cpu_varyant.py --model efficientad_s.pth --cikti cpu/pcb1_r192/efficientad_s.onnx --boyut 192 [--yalniz-st]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "egitim"))
from modeller import KANAL  # noqa: E402
from onnx_aktar import yukle  # noqa: E402


class Hafif(nn.Module):
    def __init__(self, b, boyut: int, yalniz_st: bool):
        super().__init__()
        self.b, self.boyut, self.yalniz_st = b, boyut, yalniz_st
        if yalniz_st:  # öğrencinin son Conv'unu ilk 384 kanala indir
            son = b.ogrenci[-1]
            yeni = nn.Conv2d(son.in_channels, KANAL, son.kernel_size)
            yeni.weight.data = son.weight.data[:KANAL].clone(); yeni.bias.data = son.bias.data[:KANAL].clone()
            b.ogrenci[-1] = yeni
            b.ae = None

    def forward(self, x):
        b = self.b
        x = x * b.g_carp + b.g_ekle
        xr = x if self.boyut == x.shape[-1] else F.interpolate(
            x, size=(self.boyut, self.boyut), mode="bilinear", align_corners=False)
        t = b.ogretmen(xr) * b.o_carp + b.o_ekle
        s = b.ogrenci(xr)
        d = t - s[:, :KANAL]
        h_st = b.kanal_ort(d * d) * b.st_a + b.st_b
        if self.yalniz_st:
            return h_st
        a = b.ae(x)
        if a.shape[-1] != s.shape[-1]:
            a = F.interpolate(a, size=s.shape[-2:], mode="bilinear", align_corners=False)
        d = a - s[:, KANAL:]
        h_ae = b.kanal_ort(d * d) * b.ae_a + b.ae_b
        return 0.5 * h_st + 0.5 * h_ae


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--boyut", type=int, default=256)
    p.add_argument("--yalniz-st", action="store_true")
    o = p.parse_args()
    m = Hafif(yukle(o.model, "haritalar", True), o.boyut, o.yalniz_st).eval()
    x = torch.rand(1, 3, 256, 256) * 255
    o.cikti.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(m, x, str(o.cikti), opset_version=11, input_names=["goruntu"], output_names=["harita"],
                      do_constant_folding=True, dynamo=False)
    import numpy as np
    import onnxruntime as ort
    with torch.no_grad():
        b = m(x).numpy()
    g = ort.InferenceSession(str(o.cikti), providers=["CPUExecutionProvider"]).run(None, {"goruntu": x.numpy()})[0]
    print(o.cikti, g.shape, f"fark {np.abs(b - g).max():.2e}")


if __name__ == "__main__":
    main()
