# Havadan havaya IHA tespiti — TI YOLOX-tiny-lite (ReLU, TIDL uyumlu), tek sinif.
# Giris 416x416: TI onegitimi bu cozunurlukte ve egitim karolari 320x320.
# Ortam degiskenleri: TENSORLAB, IHA_VERI, IHA_ONEGITIM.
_base_ = '{{$TENSORLAB:/root/edgeai-tensorlab}}/edgeai-mmdetection/configs_edgeailite/yolox/yolox_tiny_lite.py'

data_root = '{{$IHA_VERI:/root/iha/veri}}/'
metainfo = dict(classes=('iha', ), palette=[(40, 200, 255)])
img_scale = (416, 416)

model = dict(
    data_preprocessor=dict(batch_augments=[
        dict(type='BatchSyncRandomResize', random_size_range=(320, 512), size_divisor=32, interval=10)
    ]),
    bbox_head=dict(num_classes=1),
    test_cfg=dict(score_thr=0.01, nms=dict(type='nms', iou_threshold=0.45)))

# Hedefler kucuk (karoda ortanca ~32 px): olcekleme buyutmeye dogru kaydirildi.
train_pipeline = [
    dict(type='Mosaic', img_scale=img_scale, pad_val=114.0),
    dict(type='RandomAffine', scaling_ratio_range=(0.75, 1.75), border=(-img_scale[0] // 2, -img_scale[1] // 2)),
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

train_dataloader = dict(
    batch_size=16, num_workers=8, persistent_workers=True,
    dataset=dict(
        type='MultiImageMixDataset',
        dataset=dict(
            type='CocoDataset', data_root=data_root, metainfo=metainfo,
            ann_file='train.json', data_prefix=dict(img=''),
            pipeline=[dict(type='LoadImageFromFile'), dict(type='LoadAnnotations', with_bbox=True)],
            filter_cfg=dict(filter_empty_gt=False, min_size=8)),
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=16, num_workers=4, persistent_workers=False,
    dataset=dict(type='CocoDataset', data_root=data_root, metainfo=metainfo, ann_file='val.json',
                 data_prefix=dict(img=''), test_mode=True, pipeline=test_pipeline))
test_dataloader = dict(
    batch_size=16, num_workers=4, persistent_workers=False,
    dataset=dict(type='CocoDataset', data_root=data_root, metainfo=metainfo, ann_file='test.json',
                 data_prefix=dict(img=''), test_mode=True, pipeline=test_pipeline))
val_evaluator = dict(type='CocoMetric', ann_file=data_root + 'val.json', metric='bbox')
test_evaluator = dict(type='CocoMetric', ann_file=data_root + 'test.json', metric='bbox')

max_epochs = 16
num_last_epochs = 4
interval = 4
base_lr = 0.01
train_cfg = dict(max_epochs=max_epochs, val_interval=interval)
param_scheduler = [
    dict(type='mmdet.QuadraticWarmupLR', by_epoch=True, begin=0, end=2, convert_to_iter_based=True),
    dict(type='CosineAnnealingLR', eta_min=base_lr * 0.05, begin=2, T_max=max_epochs - num_last_epochs,
         end=max_epochs - num_last_epochs, by_epoch=True, convert_to_iter_based=True),
    dict(type='ConstantLR', by_epoch=True, factor=1, begin=max_epochs - num_last_epochs, end=max_epochs)
]
custom_hooks = [
    dict(type='YOLOXModeSwitchHook', num_last_epochs=num_last_epochs, priority=48),
    dict(type='SyncNormHook', priority=48),
    dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0001, update_buffers=True, priority=49)
]
default_hooks = dict(checkpoint=dict(interval=1, max_keep_ckpts=3, save_best='coco/bbox_mAP_50', rule='greater'),
                     logger=dict(interval=20))
auto_scale_lr = dict(enable=True, base_batch_size=64)
load_from = '{{$IHA_ONEGITIM:/root/hattat/onegitim}}/yolox_tiny_lite_416x416_20220217_checkpoint.pth'
