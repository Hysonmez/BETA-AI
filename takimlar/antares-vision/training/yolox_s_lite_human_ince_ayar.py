"""Nihai model: temel eğitimin en iyi ağırlığından (-c best_ckpt.pth) onda bir öğrenme oranıyla ince ayar.

  python edgeai-yolox/tools/train.py -f yolox_s_lite_human_ince_ayar.py -d 1 -b 16 --fp16 -c <temel_best_ckpt.pth>

Veri: ince_ayar_veri.py çıktısı (YOLOX_VERI ile de verilebilir).
"""
import os

from yolox.exp import get_exp

_kok = os.path.dirname(os.path.abspath(__file__))
_Temel = type(get_exp(os.path.join(_kok, "yolox_s_lite_human.py"), None))


class Exp(_Temel):
    def __init__(self):
        super().__init__()
        self.exp_name = "yolox_s_lite_human_ince_ayar"
        self.data_dir = os.environ.get("YOLOX_VERI") or os.path.join(_kok, "veri_ince_ayar")
        self.max_epoch = 10
        self.warmup_epochs = 1
        self.no_aug_epochs = 3
        self.eval_interval = 2
        self.basic_lr_per_img = 0.001 / 64.0
