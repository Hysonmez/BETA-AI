# 1. aşama (Seraphim, 640 giriş): TI COCO yolox_nano_lite_416x416 ağırlığından. Yalnız 1. tur koşuldu (tamga_640_epoch1.pth), 2. aşama oradan devam eder. @KOK@ = proje kök dizini.
# tamga — dron tespiti: TI yolox_nano_lite (ReLU, kartın TIDL hızlandırıcısına uygun), giriş 640, tek sınıf.
# Eğitim verisi: Seraphim Drone Detection Dataset (CC BY 4.0) — test-seti (Svanström, CC0) burada YOK.
_base_ = ['@KOK@/edgeai-tensorlab/edgeai-mmdetection/configs_edgeailite/yolox/yolox_nano_lite.py']
work_dir = '@KOK@/egitim/calisma_640'
classes = ('dron',)
metainfo = dict(classes=classes)
coco = '@KOK@/veri/seraphim/coco/'
img_scale = (640, 640)
max_epochs = 12
num_last_epochs = 2
export_onnx_model = True

model = dict(
    data_preprocessor=dict(batch_augments=[dict(type='BatchSyncRandomResize', random_size_range=(480, 704), size_divisor=32, interval=10)]),
    bbox_head=dict(num_classes=1))

train_pipeline = [
    dict(type='Mosaic', img_scale=img_scale, pad_val=114.0),
    dict(type='RandomAffine', scaling_ratio_range=(0.5, 1.5), border=(-img_scale[0] // 2, -img_scale[1] // 2)),
    dict(type='YOLOXHSVRandomAug'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='Pad', pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1, 1), keep_empty=False),
    dict(type='PackDetInputs')]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='Pad', pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))]

train_dataloader = dict(batch_size=16, num_workers=6, persistent_workers=True,
    dataset=dict(pipeline=train_pipeline, dataset=dict(data_root='', ann_file=coco + 'egitim.json', data_prefix=dict(img=''),
                 metainfo=metainfo, filter_cfg=dict(filter_empty_gt=False, min_size=1))))
val_dataloader = dict(batch_size=16, num_workers=4,
    dataset=dict(data_root='', ann_file=coco + 'dogrulama.json', data_prefix=dict(img=''), metainfo=metainfo, pipeline=test_pipeline))
test_dataloader = val_dataloader
val_evaluator = dict(ann_file=coco + 'dogrulama.json')
test_evaluator = val_evaluator

base_lr = 0.0025  # 0.01 × 16/64
optim_wrapper = dict(optimizer=dict(lr=base_lr))
train_cfg = dict(max_epochs=max_epochs, val_interval=3)
param_scheduler = [
    dict(type='mmdet.QuadraticWarmupLR', by_epoch=True, begin=0, end=1, convert_to_iter_based=True),
    dict(type='CosineAnnealingLR', eta_min=base_lr * 0.05, begin=1, T_max=max_epochs - num_last_epochs,
         end=max_epochs - num_last_epochs, by_epoch=True, convert_to_iter_based=True),
    dict(type='ConstantLR', by_epoch=True, factor=1, begin=max_epochs - num_last_epochs, end=max_epochs)]
default_hooks = dict(checkpoint=dict(interval=1, max_keep_ckpts=3, save_best='coco/bbox_mAP_50', rule='greater'),
                     logger=dict(interval=50))
custom_hooks = [
    dict(type='YOLOXModeSwitchHook', num_last_epochs=num_last_epochs, priority=48),
    dict(type='SyncNormHook', priority=48),
    dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0001, update_buffers=True, priority=49)]
auto_scale_lr = dict(enable=False, base_batch_size=64)
load_from = '@KOK@/egitim/onceden/yolox_nano_lite_416x416_20220214_checkpoint.pth'
