"""TI YOLOX-S Lite ağını kurar, COCO ağırlıklarını RGB [0, 1] girişine ve iki sınıfa uyarlar."""
import hashlib
from pathlib import Path
import urllib.request

import torch
from torch import nn

import modeller as M

DOSYA = "yolox_s_lite_640x640_20220221_checkpoint.pth"
KAYNAK = "http://software-dl.ti.com/jacinto7/esd/modelzoo/11_02_00/models/vision/detection/coco/edgeai-mmdet/"
SHA256 = "2c2c1932a507bd66d0846d2f8597da000b9fcdf3b3c4a02ff4b60edb2528f52c"
ARAC = [2, 7, 5, 3, 1]


class Algilayici(M.Algilayici):
    boyut = "s"

    def __init__(self):
        nn.Module.__init__(self)
        self.backbone, self.head = M.Piramit(128, False), M.Baslik(128, False)
        self.backbone.backbone.stem = nn.Sequential(M.Evrisim(3, 12, 3, 2), M.Evrisim(12, 32, 3))
        for m in self.modules():
            if isinstance(m, M.Evrisim):
                m.etkin = nn.ReLU(inplace=True)
        self.backbone.backbone.stem[0].etkin = nn.Identity()


def indir(yol):
    yol = Path(yol)
    mevcut = yol.exists()
    if mevcut:
        veri = yol.read_bytes()
    else:
        with urllib.request.urlopen(KAYNAK + DOSYA, timeout=90) as yanit:
            veri = yanit.read()
    if hashlib.sha256(veri).hexdigest() != SHA256:
        raise ValueError("TI ağırlıklarının SHA256 özeti yanlış")
    if not mevcut:
        yol.parent.mkdir(parents=True, exist_ok=True)
        yol.write_bytes(veri)
    return yol


def govde(ag):
    # Katmanlar TI kayıt sırasına göre dizilir.
    def csp(x):
        return [x.conv1, x.conv2, x.conv3] + [k for m in x.m for k in (m.conv1, m.conv2)]

    p, b, h = ag.backbone, ag.backbone.backbone, ag.head
    katman = list(b.stem)
    for blok in (b.dark2, b.dark3, b.dark4):
        katman += [blok[0]] + csp(blok[1])
    katman += [b.dark5[0], b.dark5[1].conv1, b.dark5[1].conv2] + csp(b.dark5[2])
    katman += [p.lateral_conv0, p.reduce_conv1] + csp(p.C3_p4) + csp(p.C3_p3)
    katman += [p.bu_conv2, p.bu_conv1] + csp(p.C3_n3) + csp(p.C3_n4)
    katman += list(h.stems)
    return katman + [k for dal in (*h.cls_convs, *h.reg_convs) for k in dal]


@torch.no_grad()
def kur(yol=DOSYA):
    durum = torch.load(indir(yol), map_location="cpu", weights_only=True)["state_dict"]
    ag = Algilayici()
    onekler = [k.removesuffix("conv_weight") for k in durum
               if k.startswith(("ema_backbone", "ema_neck", "ema_bbox_head"))
               and k.endswith("conv_weight") and "multi_level_conv" not in k]
    for on, kat in zip(onekler, govde(ag), strict=True):
        kat.conv.weight.copy_(durum[on+"conv_weight"])
        for ad in ("weight", "bias", "running_mean", "running_var"):
            getattr(kat.bn, ad).copy_(durum[on+"bn_"+ad])
    w = ag.backbone.backbone.stem[0].conv.weight
    w.copy_(w.flip(1)*255)  # TI girdisi BGR [0, 255].
    ag.coco = []
    for i in range(len(ag.head.cls_preds)):
        for ad in ("reg", "obj", "cls"):
            kat = getattr(ag.head, ad+"_preds")[i]
            on = f"ema_bbox_head_multi_level_conv_{ad}_{i}_"
            w, b = durum[on+"weight"], durum[on+"bias"]
            if ad == "cls":
                ag.coco.append((w, b))
                w, b = (torch.stack((t[0], t[ARAC].mean(0))) for t in (w, b))
            kat.weight.copy_(w)
            kat.bias.copy_(b)
    return ag
