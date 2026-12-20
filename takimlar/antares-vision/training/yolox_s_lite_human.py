"""ANTARES Vision: TI YOLOX-s-lite, tek sınıf (human). edgeai-yolox ile kullanılır.

Veri seti klasörü YOLOX_VERI (varsayılan: veri_coco), çıktı klasörü YOLOX_CIKTI (varsayılan: cikti).
"""
import os

import torch.nn as nn
from yolox.exp import Exp as _Temel


class Exp(_Temel):
    """Model tanımı TI'ın exps/default/yolox_s_ti_lite.py dosyasıyla aynıdır (ReLU, Focus yerine konv)."""

    def __init__(self):
        super().__init__()
        self.depth = 0.33
        self.width = 0.50
        self.act = "relu"
        self.exp_name = "yolox_s_lite_human"
        self.num_classes = 1
        self.data_dir = os.environ.get("YOLOX_VERI", "veri_coco")
        self.max_epoch = int(os.environ.get("YOLOX_EPOCH", 60))
        self.warmup_epochs = 3
        self.no_aug_epochs = 10
        self.eval_interval = 5
        self.multiscale_range = 0  # kartta girdi hep 640x640
        # Insanlar kucuk (~50 px): hafif artirma, YOLO26n egitimindekine yakin
        self.enable_mixup = False
        self.mosaic_scale = (0.5, 1.5)
        self.degrees = 0.0
        self.shear = 0.0
        self.output_dir = os.environ.get("YOLOX_CIKTI", "cikti")
        self.data_num_workers = 4
        self.seed = 42

    def get_model(self):
        from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead

        def init_yolo(M):
            for m in M.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eps = 1e-3
                    m.momentum = 0.03

        if getattr(self, "model", None) is None:
            in_channels = [256, 512, 1024]
            backbone = YOLOPAFPN(self.depth, self.width, in_channels=in_channels, act=self.act, conv_focus=True, split_max_pool_kernel=True)
            head = YOLOXHead(self.num_classes, self.width, in_channels=in_channels, act=self.act)
            self.model = YOLOX(backbone, head)

        self.model.apply(init_yolo)
        self.model.head.initialize_biases(1e-2)
        return self.model