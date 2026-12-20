#!/usr/bin/env python3
"""Eğitilmiş öğrenciyi ONNX'e aktarır: model/ogrenci.onnx + model/siniflar.txt. Yalnız PC.

Sabit şekil [1, 1, MEL_SAYISI, KARE_SAYISI] (TIDL dinamik şekil desteklemez), opset 13, BN evrişime
katlanır (eval modu + sabit katlama). Çıktı logit; softmax kartta CPU'da. Torch ile onnxruntime CPU
çıktısı karşılaştırılır.

Örnek:
  ~/.cache/gagahertz/venv-egitim/bin/python training/ogrenci/disa_aktar.py ~/.cache/gagahertz/veri/ogrenci/deney1/en_iyi.pt
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

TAKIM = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(TAKIM / "src"), str(Path(__file__).resolve().parent)]
from model import Ogrenci  # noqa: E402
from onisleme import KARE_SAYISI, MEL_SAYISI  # noqa: E402


def bn_katla(model):
    """Conv2d(bias=False) + BatchNorm2d çiftlerini tek Conv2d'ye katlar (eval)."""
    for mod in model.modules():
        if isinstance(mod, torch.nn.Sequential) and len(mod) >= 2 and isinstance(mod[0], torch.nn.Conv2d) \
                and isinstance(mod[1], torch.nn.BatchNorm2d):
            mod[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(mod[0], mod[1])
            mod[1] = torch.nn.Identity()
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--cikti", default=str(TAKIM / "model"))
    p.add_argument("--opset", type=int, default=13)
    a = p.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    ayar = ck["ayar"]
    model = Ogrenci(51, tuple(map(int, ayar["kanallar"].split(","))), tuple(map(int, ayar["tekrar"].split(","))))
    model.load_state_dict(ck["model"])
    model.eval()
    x = torch.randn(4, 1, MEL_SAYISI, KARE_SAYISI)
    with torch.no_grad():
        beklenen = model(x).numpy()
        bn_katla(model)
        assert np.allclose(model(x).numpy(), beklenen, atol=1e-4), "BN katlama çıktıyı değiştirdi"

    cikti = Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    onnx_yolu = cikti / "ogrenci.onnx"
    torch.onnx.export(model, torch.zeros(1, 1, MEL_SAYISI, KARE_SAYISI), str(onnx_yolu), opset_version=a.opset,
                      input_names=["logmel"], output_names=["logit"], do_constant_folding=True, dynamo=False)
    shutil.copy(TAKIM / "test-seti" / "siniflar.txt", cikti / "siniflar.txt")

    import onnx
    import onnxruntime as ort
    m = onnx.load(str(onnx_yolu))
    onnx.checker.check_model(m)
    islemler = sorted({n.op_type for n in m.graph.node})
    s = ort.InferenceSession(str(onnx_yolu), providers=["CPUExecutionProvider"])
    fark = max(float(np.abs(s.run(None, {"logmel": x[i:i + 1].numpy()})[0] - beklenen[i:i + 1]).max())
               for i in range(len(x)))
    print(f"{onnx_yolu}: {onnx_yolu.stat().st_size / 1e6:.2f} MB, işlemler {islemler}, torch-ORT en büyük fark {fark:.2e}")
    print(f"checkpoint dönem {ck.get('donem')}, doğrulama {ck.get('dogrulama')}")


if __name__ == "__main__":
    main()
