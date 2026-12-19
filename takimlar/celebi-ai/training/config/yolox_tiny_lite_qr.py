# Bu dosya Colab defteri tarafindan otomatik yazildi.
# Model tarifi TI'in yolox_tiny_lite config'inden aynen devralinir (ReLU, model_surgery=1, 416, BGR 0-255, 114 dolgu).
_base_ = ["/content/ti/edgeai-tensorlab/edgeai-mmdetection/configs_edgeailite/yolox/yolox_tiny_lite.py"]

classes = ('QR',)
metainfo = dict(classes=classes)
data_root = "/content/data/dataset_ti/"
max_epochs = 80
num_last_epochs = 10
warmup_epochs = 3
base_lr = 0.002

model = dict(bbox_head=dict(num_classes=1))

train_dataloader = dict(
    batch_size=16, num_workers=2, persistent_workers=True,
    dataset=dict(dataset=dict(
        data_root=data_root,
        ann_file="train/annotations/instances.json",
        data_prefix=dict(img="train/images/"),
        metainfo=metainfo)))
val_dataloader = dict(
    batch_size=8, num_workers=2, persistent_workers=True,
    dataset=dict(
        data_root=data_root,
        ann_file="val/annotations/instances.json",
        data_prefix=dict(img="val/images/"),
        metainfo=metainfo))
test_dataloader = val_dataloader
val_evaluator = dict(ann_file=data_root + "val/annotations/instances.json")
test_evaluator = val_evaluator

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=max_epochs, val_interval=1)
optim_wrapper = dict(optimizer=dict(lr=base_lr))
auto_scale_lr = dict(enable=False, base_batch_size=64)

# TI modelmaker'daki planin aynisi: isinma -> kosinus -> son epoch'larda sabit
param_scheduler = [
    dict(type="mmdet.QuadraticWarmupLR", by_epoch=True, begin=0, end=warmup_epochs, convert_to_iter_based=True),
    dict(type="CosineAnnealingLR", eta_min=base_lr * 0.05, begin=warmup_epochs,
         T_max=max_epochs - num_last_epochs, end=max_epochs - num_last_epochs, by_epoch=True, convert_to_iter_based=True),
    dict(type="ConstantLR", by_epoch=True, factor=1, begin=max_epochs - num_last_epochs, end=max_epochs),
]

# temel config'teki hook'larin aynisi, sadece num_last_epochs bizim degerimiz
custom_hooks = [
    dict(type="YOLOXModeSwitchHook", num_last_epochs=num_last_epochs, priority=48),
    dict(type="SyncNormHook", priority=48),
    dict(type="EMAHook", ema_type="ExpMomentumEMA", momentum=0.0001, update_buffers=True, priority=49),
]

default_hooks = dict(
    checkpoint=dict(type="CheckpointHook", interval=1, max_keep_ckpts=2,
                    save_best="coco/bbox_mAP", rule="greater"),
    logger=dict(type="LoggerHook", interval=10),
)
randomness = dict(seed=0)
load_from = "<DRIVE_ROOT>/pretrained/yolox_tiny_lite_416x416_20220217_checkpoint.pth"
work_dir = "<DRIVE_ROOT>/work_dirs/tam_egitim"
