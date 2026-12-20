"""XFeat agini karttaki hizlandiriciya (TIDL) uygun hale getirip ONNX'e cevirir ve ESDEGERLIGI kanitlar.

Degisiklikler (matematikte ayni sonuc, yalniz TIDL'in destekledigi islemlerle):
  1) Girisin InstanceNorm'u agdan cikarildi -> CPU'da (ortalama cikar, std'ye bol). Ag zaten bunu
     gradyansiz yapiyordu; kartta da on-isleme olarak yapilir.
  2) skip1: AvgPool(4, stride 4) -> art arda iki AvgPool(2, stride 2). TIDL belgesi 4x4'u dogrulamamis.
  3) _unfold2d(x, 8): unfold+reshape+permute -> pixel_unshuffle(8) (ONNX SpaceToDepth). Tek kanalli
     giriste kanal sirasi birebir ayni.
  4) Softmax/NMS/top-k/tanim ornekleme agin DISINDA (CPU) kalir; ag yalniz 3 tensor dondurur.

Kullanim: python deney/xfeat_onnx.py --boy 640 640 --cikti model/xfeat_640x640.onnx
"""
import argparse, pathlib, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KOK = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "harici" / "accelerated_features"))
from modules.model import XFeatModel  # noqa: E402


class XFeatKart(nn.Module):
    """XFeatModel ile ayni agirliklar; girdi ZATEN normalize edilmis gri goruntu (B,1,H,W)."""

    def __init__(self, asil: XFeatModel):
        super().__init__()
        self.a = asil
        self.skip1 = nn.Sequential(nn.AvgPool2d(2, 2), nn.AvgPool2d(2, 2), asil.skip1[1])

    def forward(self, x):
        a = self.a
        x1 = a.block1(x)
        x2 = a.block2(x1 + self.skip1(x))
        x3 = a.block3(x2)
        x4 = a.block4(x3)
        x5 = a.block5(x4)
        x4 = F.interpolate(x4, scale_factor=2, mode="bilinear", align_corners=False)
        x5 = F.interpolate(x5, scale_factor=4, mode="bilinear", align_corners=False)
        feats = a.block_fusion(x3 + x4 + x5)
        heatmap = a.heatmap_head(feats)
        keypoints = a.keypoint_head(F.pixel_unshuffle(x, 8))
        return feats, keypoints, heatmap


def normalize(x):  # InstanceNorm2d(1), affine yok, eps=1e-5
    m = x.mean(dim=(2, 3), keepdim=True)
    v = x.var(dim=(2, 3), keepdim=True, unbiased=False)
    return (x - m) / torch.sqrt(v + 1e-5)


def main():
    an = argparse.ArgumentParser()
    an.add_argument("--boy", type=int, nargs=2, default=[640, 640], help="yukseklik genislik (32'nin kati)")
    an.add_argument("--cikti", default=str(KOK / "model" / "xfeat_640x640.onnx"))
    a = an.parse_args()
    H, W = a.boy
    assert H % 32 == 0 and W % 32 == 0

    asil = XFeatModel().eval()
    asil.load_state_dict(torch.load(KOK / "harici/accelerated_features/weights/xfeat.pt", map_location="cpu"))
    kart = XFeatKart(asil).eval()

    # 1) PyTorch icinde esdegerlik: gercek bir hava fotografi parcasi ile
    import cv2
    im = cv2.imread(str(KOK / "veri/harita/swissimage_2021_x2595-2596_y1196-1197_0.25m.jpg"), cv2.IMREAD_GRAYSCALE)
    parca = im[3000:3000 + H, 3000:3000 + W].astype(np.float32)
    x = torch.from_numpy(parca)[None, None]
    with torch.no_grad():
        r_asil = asil(x)                 # kendi InstanceNorm'u + unfold + AvgPool4
        r_kart = kart(normalize(x))
    for ad, p, q in zip(["feats", "keypoints", "heatmap"], r_asil, r_kart):
        fark = (p - q).abs().max().item()
        print(f"PyTorch esdegerlik {ad}: sekil {tuple(q.shape)}, en buyuk fark {fark:.2e}, olcek {p.abs().max().item():.2e}")

    # 2) ONNX'e cevir
    cikti = pathlib.Path(a.cikti); cikti.parent.mkdir(parents=True, exist_ok=True)
    ornek = torch.zeros(1, 1, H, W)
    torch.onnx.export(kart, (ornek,), str(cikti), input_names=["goruntu"],
                      output_names=["tanimlar", "nokta_logit", "guven"], opset_version=17, dynamo=False)
    import onnx
    m = onnx.load(str(cikti)); onnx.checker.check_model(m)
    islemler = sorted({n.op_type for n in m.graph.node})
    print("ONNX islemleri:", islemler)
    print("ONNX boyutu:", round(cikti.stat().st_size / 1e6, 2), "MB")

    # 3) ONNX Runtime (CPU) ile ayni sonuc mu
    import onnxruntime as ort
    s = ort.InferenceSession(str(cikti), providers=["CPUExecutionProvider"])
    girdi = normalize(x).numpy()
    r_onnx = s.run(None, {"goruntu": girdi})
    for ad, p, q in zip(["feats", "keypoints", "heatmap"], r_asil, r_onnx):
        print(f"ONNX esdegerlik {ad}: en buyuk fark {np.abs(p.numpy() - q).max():.2e}")


if __name__ == "__main__":
    main()
