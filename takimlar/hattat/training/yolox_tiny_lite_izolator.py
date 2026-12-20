# Hattat — izolatör modeli: direk ayarlarının üzerine; veri 2x2 karolardır (640x360).
# İzolatörler çok küçük olduğu için rastgele ölçekleme büyütmeye doğru kaydırıldı (0.8–2.0).
_base_ = './yolox_tiny_lite_direk.py'

data_root = '{{$HATTAT_VERI:/root/hattat/veri}}/izolator/'
metainfo = dict(classes=('izolator', ), palette=[(80, 255, 80)])
img_scale = (640, 640)

train_pipeline = [
    dict(type='Mosaic', img_scale=img_scale, pad_val=114.0),
    dict(type='RandomAffine', scaling_ratio_range=(0.8, 2.0), border=(-img_scale[0] // 2, -img_scale[1] // 2)),
    dict(type='YOLOXHSVRandomAug'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='Pad', pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1, 1), keep_empty=False),
    dict(type='PackDetInputs')
]

train_dataloader = dict(
    dataset=dict(
        dataset=dict(data_root=data_root, metainfo=metainfo, ann_file='train.json'),
        pipeline=train_pipeline))
val_dataloader = dict(dataset=dict(data_root=data_root, metainfo=metainfo, ann_file='val.json'))
test_dataloader = dict(dataset=dict(data_root=data_root, metainfo=metainfo, ann_file='test.json'))
val_evaluator = dict(ann_file=data_root + 'val.json')
test_evaluator = dict(ann_file=data_root + 'test.json')

max_epochs = 36
num_last_epochs = 6
interval = 4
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
