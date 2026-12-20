"""YOLOX-s-lite'ı TI torch2onnx ile dışa aktarır; Focus katmanını birebir eşdeğer 6x6 evrişime çevirerek.

TI'ın "lite" dönüşümü (model_surgery=1) YOLOX'un Focus katmanını FocusLite ile değiştirir: FocusLite'ın
ilk evrişimi (conv_in) EĞİTİMLE öğrenilen bir katmandır, Focus'un eşdeğeri değildir. TI bu dönüşümü
eğitimden ÖNCE uygular; bu model ise dönüşümsüz eğitildi (egit_win.py), dolayısıyla dışa aktarmada
FocusLite'ın conv_in'i rastgele kalıp tespitleri bozuyordu.

Focus = 2x2 piksel bloklarını kanallara açma (space-to-depth) + 3x3 evrişim; bu, ağırlıkları yeniden
dizilmiş tek bir 6x6, adım 2, dolgu 2 evrişime matematiksel olarak eşittir (aynı dönüşüm YOLOv5 v6'da
kullanılır). Burada:
  1. Kurulan modelin Focus stem'i bu eşdeğer evrişimle değiştirilir; kontrol noktasındaki 12x3x3 ağırlık
     yüklenirken 3x6x6'ya çevrilir.
  2. TI'ın dönüşüm sözlüğünden Focus->FocusLite çıkarılır; diğerleri kalır (MaxPool 5/9/13 -> art arda
     3x3, bu da birebir eşdeğer).
  3. Eşdeğerlik rastgele girdide sayısal olarak sınanır, sonra TI'ın torch2onnx'i olduğu gibi çalışır.

Kullanım (TI eğitim ortamında, edgeai-mmdetection kökünden):
  python disa_aktar_s.py <torch2onnx argümanları...>
"""
import importlib.util
import os
import sys

import torch
from mmcv.cnn import ConvModule

import mmdet.models.backbones.csp_darknet as cd

FocusAsil = cd.Focus
# mmdet Focus.forward'daki birleştirme sırası: (dy, dx) = TL(0,0), BL(1,0), TR(0,1), BR(1,1)
GRUP = {(0, 0): 0, (1, 0): 1, (0, 1): 2, (1, 1): 3}


def focus_6x6(w3):
    """(o, 4c, 3, 3) Focus evrişim ağırlığı -> (o, c, 6, 6) eşdeğer adım-2 evrişim ağırlığı."""
    o, c4, k, _ = w3.shape
    c = c4 // 4
    w6 = w3.new_zeros(o, c, 2 * k, 2 * k)
    for (dy, dx), g in GRUP.items():
        for by in range(k):
            for bx in range(k):
                w6[:, :, 2 * by + dy, 2 * bx + dx] = w3[:, g * c:(g + 1) * c, by, bx]
    return w6


class FocusEsdeger(torch.nn.Module):
    """Focus(in, out, k=3, s=1) ile aynı çıktıyı veren tek evrişim (6x6, adım 2, dolgu 2)."""

    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, conv_cfg=None,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001), act_cfg=dict(type='Swish')):
        super().__init__()
        assert kernel_size == 3 and stride == 1, "yalnız YOLOX'un Focus(k=3, s=1) katmanı"
        self.conv = ConvModule(in_channels, out_channels, 6, stride=2, padding=2, conv_cfg=conv_cfg,
                               norm_cfg=norm_cfg, act_cfg=act_cfg)

    def forward(self, x):
        return self.conv(x)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        anahtar = prefix + 'conv.conv.weight'
        if anahtar in state_dict and state_dict[anahtar].shape[1] != self.conv.conv.weight.shape[1]:
            state_dict[anahtar] = focus_6x6(state_dict[anahtar])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def esdegerlik_sina():
    torch.manual_seed(0)
    norm, act = dict(type='BN', momentum=0.03, eps=0.001), dict(type='ReLU')
    a = FocusAsil(3, 32, 3, 1, norm_cfg=norm, act_cfg=act).eval()
    for p in a.parameters():
        torch.nn.init.normal_(p, std=0.5)
    a.conv.bn.running_mean.normal_()
    a.conv.bn.running_var.uniform_(0.5, 2.0)
    b = FocusEsdeger(3, 32, 3, 1, norm_cfg=norm, act_cfg=act).eval()
    b.load_state_dict(a.state_dict())
    x = torch.rand(2, 3, 64, 96) * 255
    fark = float((a(x) - b(x)).abs().max() / (a(x).abs().max() + 1e-9))
    print("Focus / 6x6 evrişim göreli en büyük fark: %.2e" % fark)
    assert fark < 1e-5, "eşdeğerlik tutmadı"


def main():
    esdegerlik_sina()
    yol = os.path.join(os.getcwd(), "tools", "torch2onnx.py")
    spec = importlib.util.spec_from_file_location("ti_torch2onnx", yol)
    t2o = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t2o)
    asil = t2o.get_replacement_dict
    asil_kur = t2o.build_model_from_cfg

    def kur(*a, **k):
        # Sınıfın kendisi değiştirilmez: mmdeploy Focus.forward'u adıyla yeniden yazıyor. Model kurulduktan
        # sonra yalnız stem modülü değiştirilir; kontrol noktası sonradan yüklenirken ağırlık çevrilir.
        m = asil_kur(*a, **k)
        eski = m.backbone.stem
        assert isinstance(eski, FocusAsil), type(eski)
        yeni = FocusEsdeger(eski.in_channels, eski.out_channels, eski.kernel_size, eski.stride,
                            norm_cfg=eski.conv.norm_cfg, act_cfg=eski.conv.act_cfg)
        yeni.load_state_dict(eski.state_dict())
        m.backbone.stem = yeni.to(next(eski.parameters()).device)
        return m

    t2o.build_model_from_cfg = kur

    def sozluk(surum, cfg):
        d = asil(surum, cfg)
        d.pop('mmdet_focus_to_focus_lite', None)
        return d

    t2o.get_replacement_dict = sozluk
    sys.argv = [yol] + sys.argv[1:]
    t2o.main()


if __name__ == "__main__":
    main()
