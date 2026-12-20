"""YOLOX-nano tabanlı drone dedektörü, TIDL (C7x hızlandırıcı) dostu "lite" ayarlarla.

YOLOX: Megvii-BaseDetection/YOLOX (Apache-2.0), repos/YOLOX altında.
Lite değişiklikleri (TI'ın edgeai yolox_*_lite modellerindeki fikirle aynı yönde):
  - aktivasyon SiLU yerine ReLU
  - Focus (dilimleme + birleştirme) kökü yerine 3x3, adım 2 evrişim
  - SPP'deki 5x5, 9x9, 13x13 maxpool yerine art arda 3x3 maxpool (TIDL yalnızca küçük çekirdekleri destekliyor)
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "repos" / "YOLOX"))

from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead  # noqa: E402
from yolox.models.network_blocks import BaseConv  # noqa: E402
from yolox.utils import meshgrid  # noqa: E402


# --- Mac GPU (MPS) yaması -------------------------------------------------------------
# YOLOX kafası tür dönüşümünü "torch.cuda.FloatTensor" gibi metinle yapıyor (tensor.type(str));
# MPS'te bu metin geçersiz. Aynı işlemi cihaz ve dtype nesnesiyle yapan sürümler.
def _cikis_ve_izgara(self, output, k, stride, dtype):
    grid = self.grids[k]
    batch_size = output.shape[0]
    n_ch = 5 + self.num_classes
    hsize, wsize = output.shape[-2:]
    if grid.shape[2:4] != output.shape[2:4] or grid.device != output.device:
        yv, xv = meshgrid([torch.arange(hsize), torch.arange(wsize)])
        grid = torch.stack((xv, yv), 2).view(1, 1, hsize, wsize, 2).to(output.device, output.dtype)
        self.grids[k] = grid
    output = output.view(batch_size, 1, n_ch, hsize, wsize)
    output = output.permute(0, 1, 3, 4, 2).reshape(batch_size, hsize * wsize, -1)
    grid = grid.view(1, -1, 2)
    output[..., :2] = (output[..., :2] + grid) * stride
    output[..., 2:4] = torch.exp(output[..., 2:4]) * stride
    return output, grid


def _ciktilari_coz(self, outputs, dtype):
    grids, strides = [], []
    for (hsize, wsize), stride in zip(self.hw, self.strides):
        yv, xv = meshgrid([torch.arange(hsize), torch.arange(wsize)])
        grid = torch.stack((xv, yv), 2).view(1, -1, 2)
        grids.append(grid)
        strides.append(torch.full((*grid.shape[:2], 1), stride))
    grids = torch.cat(grids, dim=1).to(outputs.device, outputs.dtype)
    strides = torch.cat(strides, dim=1).to(outputs.device, outputs.dtype)
    return torch.cat([(outputs[..., 0:2] + grids) * strides, torch.exp(outputs[..., 2:4]) * strides,
                      outputs[..., 4:]], dim=-1)


YOLOXHead.get_output_and_grid = _cikis_ve_izgara
YOLOXHead.decode_outputs = _ciktilari_coz

# YOLOX'un başka yerlerinde de (bboxes_iou vb.) x.type(y.type()) kalıbı var: MPS tür adlarını çevir
_ORJ_TYPE = torch.Tensor.type
_MPS_TURLER = {"FloatTensor": torch.float32, "HalfTensor": torch.float16, "DoubleTensor": torch.float64,
               "LongTensor": torch.int64, "IntTensor": torch.int32, "BoolTensor": torch.bool}


def _tur(self, dtype=None, non_blocking=False, **kw):
    if isinstance(dtype, str) and dtype.startswith("torch.mps."):
        return self.to(_MPS_TURLER[dtype.rsplit(".", 1)[1]])
    if dtype is None:
        return _ORJ_TYPE(self)
    return _ORJ_TYPE(self, dtype, non_blocking, **kw)


torch.Tensor.type = _tur


class SPP3(nn.Module):
    """SPPBottleneck(5, 9, 13) ile matematiksel olarak aynı, ama yalnızca 3x3 maxpool kullanır.

    TIDL 5x5 ve üstü maxpool'u (adım 1) desteklemiyor (21.11.2026 derleme kaydı). 3x3'ü iki kez
    uygulamak 5x5'e, dört kez 9x9'a, altı kez 13x13'e eşittir; TI'ın yolox_nano_lite modeli de
    aynı yolu izliyor. conv1/conv2 adları orijinalle aynı, ön eğitimli ağırlıklar yüklenir.
    """

    def __init__(self, in_channels, out_channels, act="relu"):
        super().__init__()
        gizli = in_channels // 2
        self.conv1 = BaseConv(in_channels, gizli, 1, stride=1, act=act)
        self.havuz = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.conv2 = BaseConv(gizli * 4, out_channels, 1, stride=1, act=act)

    def forward(self, x):
        x = self.conv1(x)
        p = self.havuz
        y5 = p(p(x))
        y9 = p(p(y5))
        y13 = p(p(y9))
        return self.conv2(torch.cat([x, y5, y9, y13], 1))


# Model boyları: (derinlik, genişlik, derinlemesine ayrık evrişim). nano = teslim modeli; s = 28.11.2026 adayı
# (2× geniş, normal evrişim, ~10× parametre; COCO ön eğitimi Megvii yolox_s.pth, Apache-2.0).
BOYLAR = {"nano": (0.33, 0.25, True), "s": (0.33, 0.50, False), "m": (0.67, 0.75, False)}


def yolox_lite(boy: str = "nano", sinif_sayisi: int = 1, lite: bool = True) -> YOLOX:
    derinlik, genislik, ayrik = BOYLAR[boy]
    act = "relu" if lite else "silu"
    in_channels = [256, 512, 1024]
    backbone = YOLOPAFPN(derinlik, genislik, in_channels=in_channels, act=act, depthwise=ayrik)
    head = YOLOXHead(sinif_sayisi, genislik, in_channels=in_channels, act=act, depthwise=ayrik)
    model = YOLOX(backbone, head)
    if lite:
        dark = model.backbone.backbone
        stem_cikis = dark.stem.conv.conv.out_channels
        dark.stem = BaseConv(3, stem_cikis, ksize=3, stride=2, act=act)
        spp = dark.dark5[1]
        dark.dark5[1] = SPP3(spp.conv1.conv.in_channels, spp.conv2.conv.out_channels, act=act)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eps, m.momentum = 1e-3, 0.03
    model.head.initialize_biases(1e-2)
    return model


def yolox_nano_lite(sinif_sayisi: int = 1, lite: bool = True) -> YOLOX:
    return yolox_lite("nano", sinif_sayisi, lite)


def yolox_s_lite(sinif_sayisi: int = 1, lite: bool = True) -> YOLOX:
    return yolox_lite("s", sinif_sayisi, lite)


def boy_agirliktan(sd: dict) -> str:
    """Ağırlıklardan model boyunu bulur: kök evrişimin çıkış kanalı nano'da 16, s'de 32."""
    k = next(k for k in sd if k.startswith("backbone.backbone.stem") and k.endswith(".weight"))
    return {16: "nano", 32: "s", 48: "m"}[sd[k].shape[0]]


def model_agirliktan(sd: dict, sinif_sayisi: int = 1) -> YOLOX:
    """Kayıtlı ağırlıktan (state_dict) doğru boyda modeli kurar ve ağırlıkları yükler."""
    m = yolox_lite(boy_agirliktan(sd), sinif_sayisi)
    m.load_state_dict(sd)
    return m


def onnx_disa_aktar(model: YOLOX, yol: Path, boyut: int = 416):
    """Ham kafa çıktısını (kutu çözme ve NMS olmadan) ONNX'e yazar: [1, N, 5 + sınıf]."""
    model = model.eval().cpu()
    model.head.decode_in_inference = False
    ornek = torch.zeros(1, 3, boyut, boyut)
    torch.onnx.export(
        model, ornek, str(yol), input_names=["images"], output_names=["output"],
        opset_version=11, dynamo=False,
    )
    return yol


class AyriCikisli(nn.Module):
    """Kafa çıktılarını birleştirmeden verir: her ölçek için kutu (4), güven (1, sigmoid), sınıf (C, sigmoid).

    TIDL her çıkış tensörünü ayrı ölçekle 8 bite yuvarlıyor. Tek birleşik tensörde geniş aralıklı kutu
    değerleri ölçeği belirleyip 0-1 arasındaki güveni eziyordu (21.11.2026: 18 tespitin 2'si kaldı).
    Çıkış sırası: kutu8, guven8, sinif8, kutu16, guven16, sinif16, kutu32, guven32, sinif32.
    """

    def __init__(self, model: YOLOX, sigmoid: bool = True):
        super().__init__()
        self.backbone, self.head, self.sigmoid = model.backbone, model.head, sigmoid

    def forward(self, x):
        h = self.head
        f = torch.sigmoid if self.sigmoid else (lambda t: t)
        cikislar = []
        for k, (cls_conv, reg_conv, xi) in enumerate(zip(h.cls_convs, h.reg_convs, self.backbone(x))):
            xi = h.stems[k](xi)
            reg_feat = reg_conv(xi)
            cikislar += [h.reg_preds[k](reg_feat), f(h.obj_preds[k](reg_feat)), f(h.cls_preds[k](cls_conv(xi)))]
        return tuple(cikislar)


class IkiCikisli(AyriCikisli):
    """İki çıkış: kutu [1, N, 4] ve skor [1, N, 1 + C] (güven ve sınıf, sigmoid). Tüm ölçekler birleşik.

    Ayrı çıkışlı model (9 çıkış) TIDL kalibrasyonunda takıldı (22.11.2026, 90 dk sınır). Bu düzen tek çıkışlı
    modele yakın ama kutu ile skoru ayrı 8 bit ölçeğe koyuyor.
    """

    def forward(self, x):
        c = super().forward(x)
        kutu = torch.cat([t.flatten(2) for t in c[0::3]], 2).permute(0, 2, 1)
        skor = torch.cat([torch.cat([o, s], 1).flatten(2) for o, s in zip(c[1::3], c[2::3])], 2).permute(0, 2, 1)
        return kutu, skor


def onnx_disa_aktar_ayri(model: YOLOX, yol: Path, boyut: int = 640, sigmoid: bool = True):
    sarici = AyriCikisli(model.eval().cpu(), sigmoid).eval()
    adlar = [f"{t}{s}" for s in (8, 16, 32) for t in ("kutu", "guven", "sinif")]
    torch.onnx.export(sarici, torch.zeros(1, 3, boyut, boyut), str(yol), input_names=["images"],
                      output_names=adlar, opset_version=11, dynamo=False)
    return yol


def onnx_disa_aktar_iki(model: YOLOX, yol: Path, boyut: int = 640):
    sarici = IkiCikisli(model.eval().cpu()).eval()
    torch.onnx.export(sarici, torch.zeros(1, 3, boyut, boyut), str(yol), input_names=["images"],
                      output_names=["kutu", "skor"], opset_version=11, dynamo=False)
    return yol


if __name__ == "__main__":
    cikti = Path(sys.argv[1] if len(sys.argv) > 1 else "egitim/onnx")
    cikti.mkdir(parents=True, exist_ok=True)
    for ad, lite in (("yolox_nano_lite_drone", True), ("yolox_nano_orijinal_drone", False)):
        m = yolox_nano_lite(1, lite=lite)
        n = sum(p.numel() for p in m.parameters())
        onnx_disa_aktar(m, cikti / f"{ad}.onnx")
        print(f"{ad}: {n / 1e6:.2f} M parametre -> {cikti / (ad + '.onnx')}")
