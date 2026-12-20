"""YOLOX-lite + P2 (adım 4) çıkışı: küçük nesneler için ek yüksek çözünürlüklü seviye.

PAFPN'in yukarıdan-aşağı yolu bir adım uzatılır: P3 özellikleri 1x1 ile daraltılıp
büyütülür ve gövdenin dark2 (adım 4) çıkışıyla birleştirilir -> P2. Başlık 4
seviyeye (4, 8, 16, 32) çıkar. Mevcut ağırlıklar (gövde, P3-P5, başlık) aynen
yüklenebilir; yalnız P2 dalı sıfırdan öğrenilir.
"""
import torch
import torch.nn as nn
from yolox.models import YOLOPAFPN, YOLOXHead
from yolox.models.network_blocks import BaseConv, CSPLayer


class YOLOPAFPN_P2(YOLOPAFPN):
    def __init__(self, depth=1.0, width=1.0, act='relu', depthwise=False):
        super().__init__(depth, width, in_features=('dark3', 'dark4', 'dark5'),
                         in_channels=[256, 512, 1024], depthwise=depthwise, act=act)
        self.backbone.out_features = ('dark2', 'dark3', 'dark4', 'dark5')
        c2, c3 = int(128 * width), int(256 * width)
        self.reduce_p3 = BaseConv(c3, c2, 1, 1, act=act)
        self.C3_p2 = CSPLayer(2 * c2, c2, round(3 * depth), False, depthwise=depthwise, act=act)

    def forward(self, x):
        o = self.backbone(x)
        d2, x2, x1, x0 = o['dark2'], o['dark3'], o['dark4'], o['dark5']
        fpn_out0 = self.lateral_conv0(x0)
        f_out0 = self.C3_p4(torch.cat([self.upsample(fpn_out0), x1], 1))
        fpn_out1 = self.reduce_conv1(f_out0)
        pan_out2 = self.C3_p3(torch.cat([self.upsample(fpn_out1), x2], 1))
        p2 = self.C3_p2(torch.cat([self.upsample(self.reduce_p3(pan_out2)), d2], 1))
        pan_out1 = self.C3_n3(torch.cat([self.bu_conv2(pan_out2), fpn_out1], 1))
        pan_out0 = self.C3_n4(torch.cat([self.bu_conv1(pan_out1), fpn_out0], 1))
        return p2, pan_out2, pan_out1, pan_out0


def p2_basligi(num_classes, width, act='relu', depthwise=False):
    return YOLOXHead(num_classes, width, strides=[4, 8, 16, 32],
                     in_channels=[128, 256, 512, 1024], act=act, depthwise=depthwise)
