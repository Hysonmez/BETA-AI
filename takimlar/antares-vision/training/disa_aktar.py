"""En iyi ağırlığı ham başlıklı ONNX'e aktarır: çıkışlar p3, p4, p5 = (1, 4+1+nc, H, W) ham değerler.

Girdi: 1x3x640x640, BGR, 0-255 (normalizasyon yok), letterbox sol üst, dolgu 114.
"""
import argparse
import os

import torch
from yolox.exp import get_exp     # edgeai-yolox PYTHONPATH'te olmalı


class Ham(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.govde, self.bas = model.backbone, model.head

    def forward(self, x):
        cikti, b = [], self.bas
        for k, f in enumerate(self.govde(x)):
            f = b.stems[k](f)
            reg = b.reg_convs[k](f)
            cikti.append(torch.cat([b.reg_preds[k](reg), b.obj_preds[k](reg),
                                    b.cls_preds[k](b.cls_convs[k](f))], 1))
        return tuple(cikti)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agirlik", required=True, help="eğitimin best_ckpt.pth dosyası")
    ap.add_argument("--out", default="model.onnx")
    a = ap.parse_args()
    deney = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolox_s_lite_human.py")
    model = get_exp(deney, None).get_model().eval()
    model.load_state_dict(torch.load(a.agirlik, map_location="cpu", weights_only=False)["model"])
    torch.onnx.export(Ham(model), torch.zeros(1, 3, 640, 640), a.out, input_names=["images"],
                      output_names=["p3", "p4", "p5"], opset_version=12, dynamo=False)


if __name__ == "__main__":
    main()
