# tamga v2 — Seraphim (CC BY 4.0) + dronsuz Open Images (CC BY 2.0) + sentetik küçük dron; kayıt seçimi dağılım-dışı doğrulamayla (DUT + ayrılmış dronsuz).
# Halmstad (test-seti) burada YOK. DUT eğitimi (veri/dut/coco_egitim.json) lisans kararı gelene kadar KAPALI.
_base_ = ['./tamga_yolox_nano_lite_640b.py']
kok = '../'
work_dir = kok + 'egitim/calisma_v2'
load_from = kok + 'egitim/onceden/tamga_640_epoch1.pth'
max_epochs = 9
num_last_epochs = 2
base_lr = 0.0025
img_scale = (640, 640)
meta = dict(classes=('dron',))

train_pipeline = [
    dict(type='Mosaic', img_scale=img_scale, pad_val=114.0),
    dict(type='RandomAffine', scaling_ratio_range=(0.25, 1.5), border=(-320, -320)),
    dict(type='YOLOXHSVRandomAug'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='Pad', pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(2, 2), keep_empty=False),  # keep_empty=False: boş görüntüler ATILMAZ
    dict(type='PackDetInputs')]
yukle = [dict(type='LoadImageFromFile', backend_args=None), dict(type='LoadAnnotations', with_bbox=True)]
kaynaklar = [dict(type='CocoDataset', data_root='', ann_file=kok + f, data_prefix=dict(img=''), metainfo=meta, pipeline=yukle,
                  filter_cfg=dict(filter_empty_gt=False, min_size=1))
             for f in ('veri/seraphim/coco/egitim.json', 'veri/openimages/dronsuz_egitim.json', 'veri/sentetik/v1/sentetik.json')]
train_dataloader = dict(batch_size=16, num_workers=12, persistent_workers=True,
    dataset=dict(_delete_=True, type='MultiImageMixDataset', pipeline=train_pipeline,
                 dataset=dict(type='ConcatDataset', datasets=kaynaklar)))
dogrulama = kok + 'veri/dogrulama/dogrulama.json'
val_dataloader = dict(dataset=dict(ann_file=dogrulama, filter_cfg=dict(filter_empty_gt=False), test_mode=True))
test_dataloader = dict(dataset=dict(ann_file=dogrulama, filter_cfg=dict(filter_empty_gt=False), test_mode=True))
val_evaluator = dict(ann_file=dogrulama)
test_evaluator = dict(ann_file=dogrulama)

train_cfg = dict(max_epochs=max_epochs, val_interval=1, dynamic_intervals=None)
param_scheduler = [
    dict(type='CosineAnnealingLR', eta_min=base_lr * 0.05, begin=0, T_max=max_epochs - num_last_epochs,
         end=max_epochs - num_last_epochs, by_epoch=True, convert_to_iter_based=True),
    dict(type='ConstantLR', by_epoch=True, factor=1, begin=max_epochs - num_last_epochs, end=max_epochs)]
default_hooks = dict(checkpoint=dict(interval=1, max_keep_ckpts=-1, save_best='coco/bbox_mAP_50', rule='greater'))
custom_hooks = [
    dict(type='YOLOXModeSwitchHook', num_last_epochs=num_last_epochs, priority=48),
    dict(type='SyncNormHook', priority=48),
    dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0001, update_buffers=True, priority=49),
    dict(type='EarlyStoppingHook', monitor='coco/bbox_mAP_50', rule='greater', patience=2, min_delta=0.0),
    # çökmeye karşı ara kayıt: 500 adımda bir, son 2 tanesi tutulur (tur sonu kayıtları ayrıca durur)
    dict(type='CheckpointHook', interval=500, by_epoch=False, max_keep_ckpts=2, save_last=False)]
