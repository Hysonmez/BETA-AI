"""cikti/en_iyi.pt -> cikti/model.onnx ve test uçuşlarında ölçüm."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from model import UNet
from ortak import GENISLIK, SINIFLAR, YUKSEKLIK, karisiklik, metrikler, oku, on_isle


class Cikarim(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return self.m(x).argmax(1, keepdim=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cikti", default="cikti")
    a.add_argument("--test", default="veri/hazir/test")
    a = a.parse_args()
    m = UNet(on_egitimli=False)
    m.load_state_dict(torch.load(Path(a.cikti) / "en_iyi.pt", map_location="cpu"))
    m = Cikarim(m).eval()
    yol = str(Path(a.cikti) / "model.onnx")
    torch.onnx.export(m, (torch.zeros(1, 3, YUKSEKLIK, GENISLIK),), yol, opset_version=17, dynamo=False,
                      input_names=["giris"], output_names=["maske"])
    onnx.save(onnx.shape_inference.infer_shapes(onnx.load(yol), strict_mode=True), yol)  # TIDL ara katman boyutlarını ister
    onnx.checker.check_model(yol)
    o = ort.InferenceSession(yol, providers=["CPUExecutionProvider"])
    k, fark = 0, []
    goruntuler = sorted((Path(a.test) / "goruntuler").glob("*.png"))
    if not goruntuler:
        raise SystemExit(f"{a.test} boş. Önce 2_hazirla.py çalıştırın.")
    for n, g in enumerate(goruntuler):
        x = on_isle(oku(g))
        t = o.run(None, {"giris": x})[0][0, 0].astype(np.uint8)
        if n < 3:
            with torch.no_grad():
                fark.append((m(torch.from_numpy(x))[0, 0].numpy() != t).mean())
        mask = oku(g.parent.parent / "maskeler" / g.name, cv2.IMREAD_UNCHANGED)
        k = k + karisiklik(mask, cv2.resize(t, mask.shape[::-1], interpolation=cv2.INTER_NEAREST))
    miou, iou, yanlis = metrikler(k)
    print(f"{yol} hazır. PyTorch ile farklı piksel oranı: %{100*max(fark):.3f}")
    print(f"TEST  mIoU {miou:.3f}   yanlış güvenli %{100*yanlis:.1f}   ({len(goruntuler)} görüntü)")
    for s, v in zip(SINIFLAR, iou):
        print(f"  {s:12s} IoU {v:.3f}")


if __name__ == "__main__":
    main()
