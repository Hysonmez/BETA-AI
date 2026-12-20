# T3 - YOLOX-s-lite, SIFIRDAN egitim (hazir agirlik YOK)
# Roboflow COCO duzeni: <kok>/{train,valid,test}/_annotations.coco.json + resimler ayni klasorde
# Konum: edgeai-tensorlab/edgeai-mmdetection/configs_edgeailite/yolox/yolox_s_lite_t3.py
# Temel: TI'in yolox_s_lite.py (ReLU'lu "lite" model) -> mmdet yolox_s_8xb8-300e_coco.py
_base_ = ['./yolox_s_lite.py']

# ---- veri ----
data_root = '/home/neuacena/veri_rf/'   # Roboflow COCO zip'inin acildigi klasor (kendi yolunuzla degistirin)
classes = ('araba', 'arama_kurtarma', 'insan')   # SIRA SABIT: 0,1,2
metainfo = dict(classes=classes)
img_scale = (640, 640)

# ---- egitim suresi / hiz ----
max_epochs = 150          # ~ 3-4 saat (RTX 5070 Laptop, batch 8, AMP)
num_last_epochs = 15      # son 15 epoch mozaik/mixup kapali (YOLOX standardi)
warmup_epochs = 5
batch_size = 8            # 8 GB icin guvenli; bellek hatasi olursa 6 yap
base_lr = 0.002           # 0.01 @ batch 64 -> batch 8 icin olceklendi (biraz yukari)

# ---- SIFIRDAN: hicbir agirlik yuklenmez ----
load_from = None
resume = False

model = dict(bbox_head=dict(num_classes=3))

# Renk: arama_kurtarma'yi MAVI renk ayiriyor -> ton (hue) kaydirma KAPALI.
# Parlaklik/doygunluk degisimi acik kaliyor (Ultralytics egitimindeki hsv_h=0 ile ayni mantik).
train_pipeline = [
    dict(type='Mosaic', img_scale=img_scale, pad_val=114.0),
    dict(type='RandomAffine', scaling_ratio_range=(0.1, 2),
         border=(-img_scale[0] // 2, -img_scale[1] // 2)),
    dict(type='MixUp', img_scale=img_scale, ratio_range=(0.8, 1.6), pad_val=114.0),
    dict(type='YOLOXHSVRandomAug', hue_delta=0, saturation_delta=30, value_delta=30),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='Pad', pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1, 1), keep_empty=False),
    dict(type='PackDetInputs'),
]

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=6,
    persistent_workers=True,
    dataset=dict(
        type='MultiImageMixDataset',
        dataset=dict(
            type='CocoDataset',
            data_root=data_root,
            metainfo=metainfo,
            ann_file='train/_annotations.coco.json',
            data_prefix=dict(img='train/'),
            # arka plan (bos etiketli) resimler ATILMASIN
            filter_cfg=dict(filter_empty_gt=False, min_size=1),
        ),
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size=8,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='valid/_annotations.coco.json',
        data_prefix=dict(img='valid/'),
    ),
)
val_evaluator = dict(ann_file=data_root + 'valid/_annotations.coco.json', classwise=True)

# test seti (72 resim) - sadece tools/test.py ile, egitim sirasinda kullanilmaz
test_dataloader = dict(
    batch_size=8,
    num_workers=4,
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        metainfo=metainfo,
        ann_file='test/_annotations.coco.json',
        data_prefix=dict(img='test/'),
    ),
)
test_evaluator = dict(ann_file=data_root + 'test/_annotations.coco.json', classwise=True)

train_cfg = dict(max_epochs=max_epochs, val_interval=1)

optim_wrapper = dict(optimizer=dict(lr=base_lr))

param_scheduler = [
    dict(type='mmdet.QuadraticWarmupLR', by_epoch=True, begin=0, end=warmup_epochs,
         convert_to_iter_based=True),
    dict(type='CosineAnnealingLR', eta_min=base_lr * 0.05, begin=warmup_epochs,
         T_max=max_epochs - num_last_epochs, end=max_epochs - num_last_epochs,
         by_epoch=True, convert_to_iter_based=True),
    dict(type='ConstantLR', by_epoch=True, factor=1,
         begin=max_epochs - num_last_epochs, end=max_epochs),
]

# en iyi modeli valid mAP50'ye gore sakla (best_coco_bbox_mAP_50_epoch_XX.pth)
default_hooks = dict(
    checkpoint=dict(interval=5, max_keep_ckpts=2,
                    save_best='coco/bbox_mAP_50', rule='greater'),
    logger=dict(interval=50),
)

custom_hooks = [
    dict(type='YOLOXModeSwitchHook', num_last_epochs=num_last_epochs, priority=48),
    dict(type='SyncNormHook', priority=48),
    dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0001,
         update_buffers=True, priority=49),
]

# egitim sonunda otomatik ONNX cikarma KAPALI (son epoch'u cikarir);
# en iyi checkpoint'i tools/torch2onnx.py ile ayrica cikariyoruz.
export_onnx_model = False
