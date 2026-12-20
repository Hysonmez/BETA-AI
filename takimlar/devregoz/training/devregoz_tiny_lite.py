# devregoz training config (MMEngine), derived from TI edgeai-mmdetection r11.0
# configs_edgeailite/yolox/yolox_tiny_lite.py. Run inside the `train` container:
#   cd /work/edgeai-tensorlab/edgeai-mmdetection
#   DEVREGOZ_DATA=/veri/coco-v1 DEVREGOZ_PRETRAINED=/work/pretrained/yolox_tiny_lite_416x416_20220217_checkpoint.pth \
#   DEVREGOZ_EPOCHS=30 python3 tools/train.py /repo/takimlar/devregoz/training/devregoz_tiny_lite.py --work-dir /veri/v1
# Decisions (docs/kararlar.md): 640 input everywhere, no flip, seed 42, best checkpoint by val AP50.
_base_ = '/work/edgeai-tensorlab/edgeai-mmdetection/configs_edgeailite/yolox/yolox_tiny_lite.py'

classes = ('entegre', 'usb_a', 'ethernet', 'pin_header', 'buton', 'dc_jak', 'hdmi', 'ses_jaki', 'anahtar',
           'usb_b', 'usb_c', 'usb_micro', 'sogutucu', 'jumper')
data_root = '{{$DEVREGOZ_DATA:/veri/coco-v1}}/'
max_epochs = int('{{$DEVREGOZ_EPOCHS:30}}')
num_last_epochs = int('{{$DEVREGOZ_LAST_EPOCHS:5}}')
warmup_epochs = int('{{$DEVREGOZ_WARMUP_EPOCHS:2}}')
batch_size = int('{{$DEVREGOZ_BATCH:4}}')
base_lr = float('{{$DEVREGOZ_LR:0.000625}}')
img_scale = (640, 640)

randomness = dict(seed=42, deterministic=False)
load_from = '{{$DEVREGOZ_PRETRAINED:/work/pretrained/yolox_tiny_lite_416x416_20220217_checkpoint.pth}}'
export_onnx_model = False  # export is done by training/export_onnx.py from the selected checkpoint

model = dict(
    data_preprocessor=dict(batch_augments=[
        dict(type='BatchSyncRandomResize', random_size_range=(640, 640), size_divisor=32, interval=10)]),
    bbox_head=dict(num_classes=14),
    test_cfg=dict(score_thr=0.01, nms=dict(type='nms', iou_threshold=0.45), max_per_img=200))

train_pipeline = [
    dict(type='Mosaic', img_scale=img_scale, pad_val=114.0),
    dict(type='RandomAffine', scaling_ratio_range=(0.8, 1.2), max_rotate_degree=0.0,
         border=(-img_scale[0] // 2, -img_scale[1] // 2)),
    dict(type='YOLOXHSVRandomAug'),
    dict(type='RandomFlip', prob=0.0),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='Pad', pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1, 1), keep_empty=False),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='Pad', pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]

train_dataset = dict(
    pipeline=train_pipeline,
    dataset=dict(data_root=data_root, ann_file='annotations/instances_train.json',
                 data_prefix=dict(img='train/'), metainfo=dict(classes=classes),
                 filter_cfg=dict(filter_empty_gt=False, min_size=1)))
train_dataloader = dict(batch_size=batch_size, num_workers=4, dataset=train_dataset)
val_dataloader = dict(batch_size=1, num_workers=2, dataset=dict(
    data_root=data_root, ann_file='annotations/instances_val.json', data_prefix=dict(img='val/'),
    metainfo=dict(classes=classes), pipeline=test_pipeline, test_mode=True))
test_dataloader = val_dataloader
val_evaluator = dict(type='CocoMetric', ann_file=data_root + 'annotations/instances_val.json',
                     metric='bbox', classwise=True)
test_evaluator = val_evaluator

optim_wrapper = dict(optimizer=dict(type='SGD', lr=base_lr, momentum=0.9, weight_decay=5e-4, nesterov=True))
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
cosine_end = max_epochs - num_last_epochs
param_scheduler = [
    dict(type='mmdet.QuadraticWarmupLR', by_epoch=True, begin=0, end=warmup_epochs, convert_to_iter_based=True),
    dict(type='CosineAnnealingLR', eta_min=base_lr * 0.05, begin=warmup_epochs, T_max=cosine_end,
         end=cosine_end, by_epoch=True, convert_to_iter_based=True),
    dict(type='ConstantLR', by_epoch=True, factor=1, begin=cosine_end, end=max_epochs),
]
if cosine_end <= warmup_epochs:  # 2-epoch smoke run: MMEngine rejects an empty cosine interval
    param_scheduler.pop(1)
default_hooks = dict(checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=3,
                                     save_best='coco/bbox_mAP_50', rule='greater'))
custom_hooks = [
    dict(type='YOLOXModeSwitchHook', num_last_epochs=num_last_epochs, priority=48),
    dict(type='SyncNormHook', priority=48),
    dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0001, update_buffers=True, priority=49),
]
auto_scale_lr = dict(enable=False, base_batch_size=64)
