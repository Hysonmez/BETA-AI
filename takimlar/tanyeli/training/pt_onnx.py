"""YOLO11 .pt -> sabit girisli ONNX. Kafa 6 conv cikisinda kesilir (DFL/NMS karttaki islemcide numpy ile yapilir)."""
import argparse, torch
from torch.onnx._internal import onnx_proto_utils
# Yalnizca ozel onnxscript fonksiyonlari icin onnx paketi ister; modelde yok, adimi atla.
onnx_proto_utils._add_onnxscript_fn = lambda b, c: b
from ultralytics import YOLO

class Kesik(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        y = []
        for k in self.m.model[:-1]:
            if k.f != -1:
                x = y[k.f] if isinstance(k.f, int) else [x if j == -1 else y[j] for j in k.f]
            x = k(x); y.append(x if k.i in self.m.save else None)
        d = self.m.model[-1]
        out = []
        for i, j in enumerate(d.f):
            f = x if j == -1 else y[j]
            out += [d.cv2[i](f), d.cv3[i](f)]
        return tuple(out)

class Bolunmus(torch.nn.Module):
    """Conv+SiLU'yu cikis kanallarinda ikiye boler; sonuc birebir aynidir. Kartin C7x yazilimi (11.0),
    ciktisi ic bellege sigmayip DDR'a tasinan carpma katmaninda donuyor; yarim parcalar sigar."""
    def __init__(self, c):
        super().__init__(); k, n = c.conv, c.conv.out_channels // 2
        assert k.groups == 1
        self.p = torch.nn.ModuleList()
        for d in (slice(0, n), slice(n, None)):
            y = torch.nn.Conv2d(k.in_channels, n, k.kernel_size, k.stride, k.padding, bias=True)
            y.weight.data, y.bias.data = k.weight.data[d].clone(), k.bias.data[d].clone(); self.p.append(y)
        self.act = c.act
    def forward(self, x):
        return torch.cat([self.act(p(x)) for p in self.p], 1)

ap = argparse.ArgumentParser()
ap.add_argument("pt"); ap.add_argument("cikti"); ap.add_argument("--boyut", type=int, default=640)
ap.add_argument("--bol", nargs="*", default=["4.cv2"], help="cikisi iki yariya bolunecek conv (kartin ic bellegine sigmayan SiLU)")
ap.add_argument("--en-boy", type=int, nargs=2, default=None, metavar=("YUKSEKLIK", "GENISLIK"))
a = ap.parse_args()
h, w = a.en_boy or (a.boyut, a.boyut)
m = YOLO(a.pt).model.float().eval().fuse()
# TIDL 5x5 havuzlamayi dogrulamamis; ust uste iki 3x3 (adim 1) birebir ayni sonucu verir
for mod in m.modules():
    if hasattr(mod, 'forward_split'):  # chunk() yerine sabit boyutlu split: Shape/Gather/Slice uretmez
        mod.forward = mod.forward_split
    if isinstance(getattr(mod, 'm', None), torch.nn.MaxPool2d) and mod.m.kernel_size == 5:
        mod.m = torch.nn.Sequential(torch.nn.MaxPool2d(3, 1, 1), torch.nn.MaxPool2d(3, 1, 1))
ornek = torch.rand(1, 3, h, w); once = Kesik(m)(ornek)
for ad in a.bol:
    kat, alt = ad.split("."); setattr(m.model[int(kat)], alt, Bolunmus(getattr(m.model[int(kat)], alt)))
print("bolme farki (0 olmali):", max(float((p - q).abs().max()) for p, q in zip(once, Kesik(m)(ornek))))
torch.onnx.export(Kesik(m), torch.zeros(1, 3, h, w), a.cikti, opset_version=11, dynamo=False,
    input_names=["images"], output_names=["kutu8","sinif8","kutu16","sinif16","kutu32","sinif32"], do_constant_folding=True)
print("tamam", a.cikti, h, w)
