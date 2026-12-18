# Hattat — direk modeli: TI YOLOX-tiny-lite (ReLU, model ameliyatı ile TIDL uyumlu), tek sınıf.
# Ortam değişkenleri: TENSORLAB (edgeai-tensorlab yolu), HATTAT_VERI (veri_hazirla.py çıktısı),
# HATTAT_ONEGITIM (TI COCO ağırlıklarının klasörü).
_base_ = '{{$TENSORLAB:/root/edgeai-tensorlab}}/edgeai-mmdetection/configs_edgeailite/yolox/yolox_tiny_lite.py'

data_root = '{{$HATTAT_VERI:/root/hattat/veri}}/direk/'
metainfo = dict(classes=('direk', ), palette=[(255, 160, 40)])
img_scale = (640, 640)

model = dict(
    data_preprocessor=dict(batch_augments=[
        dict(type='BatchSyncRandomResize', random_size_range=(480, 736), size_divisor=32, interval=10)
    ]),
    bbox_head=dict(num_classes=1),
    test_cfg=dict(score_thr=0.01, nms=dict(type='nms', iou_threshold=0.45)))

train_pipeline = [
    dict(type='Mosaic', img_scale=img_scale, pad_val=114.0),
    dict(type='RandomAffine', scaling_ratio_range=(0.5, 1.5), border=(-img_scale[0] // 2, -img_scale[1] // 2)),
    dict(type='YOLOXHSVRandomAug'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='Pad', pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1, 1), keep_empty=False),
    dict(type='PackDetInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='Pad', pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))
]

# İşçi sayısı bilinçli olarak düşük: aynı makinede derleme de çalışırken bellek baskısını önlemek için
train_dataloader = dict(
    batch_size=8, num_workers=2, persistent_workers=True,
    dataset=dict(
        type='MultiImageMixDataset',
        dataset=dict(
            type='CocoDataset', data_root=data_root, metainfo=metainfo,
            ann_file='train.json', data_prefix=dict(img=''),
            pipeline=[dict(type='LoadImageFromFile'), dict(type='LoadAnnotations', with_bbox=True)],
            filter_cfg=dict(filter_empty_gt=False, min_size=32)),
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=8, num_workers=1, persistent_workers=False,
    dataset=dict(type='CocoDataset', data_root=data_root, metainfo=metainfo, ann_file='val.json',
                 data_prefix=dict(img=''), test_mode=True, pipeline=test_pipeline))
test_dataloader = dict(
    batch_size=8, num_workers=1, persistent_workers=False,
    dataset=dict(type='CocoDataset', data_root=data_root, metainfo=metainfo, ann_file='test.json',
                 data_prefix=dict(img=''), test_mode=True, pipeline=test_pipeline))
val_evaluator = dict(type='CocoMetric', ann_file=data_root + 'val.json', metric='bbox')
test_evaluator = dict(type='CocoMetric', ann_file=data_root + 'test.json', metric='bbox')

max_epochs = 80
num_last_epochs = 10
interval = 5
base_lr = 0.01
train_cfg = dict(max_epochs=max_epochs, val_interval=interval)
param_scheduler = [
    dict(type='mmdet.QuadraticWarmupLR', by_epoch=True, begin=0, end=3, convert_to_iter_based=True),
    dict(type='CosineAnnealingLR', eta_min=base_lr * 0.05, begin=3, T_max=max_epochs - num_last_epochs,
         end=max_epochs - num_last_epochs, by_epoch=True, convert_to_iter_based=True),
    dict(type='ConstantLR', by_epoch=True, factor=1, begin=max_epochs - num_last_epochs, end=max_epochs)
]
custom_hooks = [
    dict(type='YOLOXModeSwitchHook', num_last_epochs=num_last_epochs, priority=48),
    dict(type='SyncNormHook', priority=48),
    dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0001, update_buffers=True, priority=49)
]
default_hooks = dict(checkpoint=dict(interval=interval, max_keep_ckpts=2, save_best='coco/bbox_mAP_50', rule='greater'),
                     logger=dict(interval=10))
auto_scale_lr = dict(enable=True, base_batch_size=64)
load_from = '{{$HATTAT_ONEGITIM:/root/hattat/onegitim}}/yolox_tiny_lite_416x416_20220217_checkpoint.pth'
