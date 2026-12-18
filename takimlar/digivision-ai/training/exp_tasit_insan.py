"""YOLOX-lite eğitim deneyi: drone görüntüsünde taşıt + insan.

Ortam değişkenleri:
  VERI_KOK   veri_hazir klasörü (images/, annotations/)
  MODEL_BOY  s | tiny | nano   (varsayılan s)
  EPOK       toplam epok (varsayılan 40)
  P2         1 ise adım-4 (P2) seviyesi eklenir (küçük nesneler)
"""
import os
import sys

import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yolox.exp import Exp as TemelExp  # noqa: E402
from lite_model import lite_yap, denetle  # noqa: E402

BOYLAR = {'s': (0.33, 0.50), 'tiny': (0.33, 0.375), 'nano': (0.33, 0.25)}


class Exp(TemelExp):
    def __init__(self):
        super().__init__()
        self.boy = os.environ.get('MODEL_BOY', 's')
        self.depth, self.width = BOYLAR[self.boy]
        self.num_classes = 2
        self.act = 'relu'
        self.data_dir = os.environ['VERI_KOK']
        self.train_ann, self.val_ann, self.test_ann = 'train.json', 'val.json', 'test.json'
        # 16:9 giriş: küçük nesneler için 4K -> 960x544 (yükseklik, genişlik)
        self.input_size = (544, 960)
        self.test_size = (544, 960)
        self.multiscale_range = 3
        self.max_epoch = int(os.environ.get('EPOK', 40))
        self.no_aug_epochs = 5
        self.warmup_epochs = 2
        self.eval_interval = 5
        # 12 işçi + değerlendirmedeki ek işçiler bellek baskısı yarattı (17 Ara systemd-oomd); 8 yeterli.
        self.data_num_workers = int(os.environ.get('ISCI', 8))
        self.mosaic_scale = (0.5, 1.5)   # küçük nesneleri daha da küçültme
        self.mixup_prob = 0.3
        self.degrees = 5.0
        self.shear = 1.0
        self.max_etiket = 500
        self.p2 = os.environ.get('P2', '0') == '1'
        self.exp_name = f'yolox_{self.boy}_lite{"_p2" if self.p2 else ""}_960'
        # İnce ayar (FT=1): eğitilmiş modelden, hassas kip ölçeğindeki kesitlerle (veri_ft) devam.
        # Mozaik ölçeği yukarı kaydırılır: küçük insanlar ağa daha büyük gösterilir.
        if os.environ.get('FT', '0') == '1':
            self.warmup_epochs = 1
            self.no_aug_epochs = 3
            self.basic_lr_per_img = 0.01 / 64.0 * 0.5
            self.min_lr_ratio = 0.05
            self.mosaic_scale = (0.5, 1.8)
            self.exp_name += '_ft'
        if self.boy == 'nano':
            from yolox.models.network_blocks import DWConv  # noqa: F401
            self.depthwise = True

    def get_model(self):
        from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead
        if getattr(self, 'model', None) is None:
            dw = getattr(self, 'depthwise', False)
            ch = [256, 512, 1024]
            if self.p2:
                from p2_model import YOLOPAFPN_P2, p2_basligi
                backbone = YOLOPAFPN_P2(self.depth, self.width, act=self.act, depthwise=dw)
                head = p2_basligi(self.num_classes, self.width, act=self.act, depthwise=dw)
            else:
                backbone = YOLOPAFPN(self.depth, self.width, in_channels=ch, act=self.act, depthwise=dw)
                head = YOLOXHead(self.num_classes, self.width, in_channels=ch, act=self.act, depthwise=dw)
            self.model = lite_yap(YOLOX(backbone, head))
            denetle(self.model)
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eps, m.momentum = 1e-3, 0.03
        self.model.head.initialize_biases(1e-2)
        self.model.train()
        return self.model

    def get_dataset(self, cache=False, cache_type='ram'):
        from yolox.data import COCODataset, TrainTransform
        return COCODataset(data_dir=self.data_dir, json_file=self.train_ann, name='images/train',
                           img_size=self.input_size,
                           preproc=TrainTransform(max_labels=self.max_etiket, flip_prob=self.flip_prob,
                                                  hsv_prob=self.hsv_prob),
                           cache=cache, cache_type=cache_type)

    def get_data_loader(self, batch_size, is_distributed, no_aug=False, cache_img=None):
        # Temel sınıfın kodu, max_labels'ı sabit 120 kullanıyor; kalabalık sahneler için büyütülür.
        from yolox.data import TrainTransform
        yukleyici = super().get_data_loader(batch_size, is_distributed, no_aug, cache_img)
        self.dataset.preproc = TrainTransform(max_labels=self.max_etiket, flip_prob=self.flip_prob,
                                              hsv_prob=self.hsv_prob)
        return yukleyici

    def get_eval_dataset(self, **kwargs):
        from yolox.data import COCODataset, ValTransform
        testdev = kwargs.get('testdev', False)
        return COCODataset(data_dir=self.data_dir, json_file=self.test_ann if testdev else self.val_ann,
                           name='images/test' if testdev else 'images/val', img_size=self.test_size,
                           preproc=ValTransform(legacy=kwargs.get('legacy', False)))
