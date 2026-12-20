"""Bir PyTorch kontrol noktasını (en_iyi.pt) ONNX'e çevirir.

  python disa_aktar.py --mimari regnetx --agirlik en_iyi.pt --cikti saat.onnx
Girdi: 1x3x224x224 float32, RGB, 0-255 aralığında (normalizasyon modelin içinde). Çıktı: 1x4 (sin/cos akrep, sin/cos yelkovan).
"""
import argparse
from pathlib import Path

import torch

from egit import MIMARILER, model_kur, onnx_aktar

ap = argparse.ArgumentParser()
ap.add_argument("--mimari", choices=MIMARILER, required=True)
ap.add_argument("--agirlik", type=Path, required=True)
ap.add_argument("--cikti", type=Path, required=True)
a = ap.parse_args()
model = model_kur(a.mimari)
model.load_state_dict(torch.load(a.agirlik, map_location="cpu"))
a.cikti.parent.mkdir(parents=True, exist_ok=True)
onnx_aktar(model, a.cikti)
print("yazıldı:", a.cikti, f"{a.cikti.stat().st_size / 1e6:.1f} MB")
