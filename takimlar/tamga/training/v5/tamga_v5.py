# tamga v5-nano (Colab): v2-nano 9. turdan 3 turluk ince ayar. v4 dronların çoğunu unuttu (dronsuz pay ~%36); burada dronsuz pay ~%14.
# Veri: Seraphim TAMAMI + dronsuz Open Images + sentetik + AOT + Halmstad EĞİTİM yarısı; "renkli dronsuz" yok. Tur seçimi: Halmstad DOĞRULAMA. Halmstad TEST burada YOK.
_base_ = ['./tamga_v2.py']
kok = '@KOK@/'
work_dir = kok + 'egitim/calisma_v5'
load_from = kok + 'egitim/v2n_epoch9.pth'
export_onnx_model = False
max_epochs = 3
num_last_epochs = 1
base_lr = 0.0005
meta = dict(classes=('dron',))
yukle = [dict(type='LoadImageFromFile', backend_args=None), dict(type='LoadAnnotations', with_bbox=True)]
train_dataloader = dict(batch_size=16, num_workers=8, persistent_workers=True,
    dataset=dict(_delete_=True, type='MultiImageMixDataset', pipeline={{_base_.train_pipeline}},
                 dataset=dict(type='CocoDataset', data_root='', ann_file=kok + 'veri/egitim_v5.json', data_prefix=dict(img=''),
                              metainfo=meta, pipeline=yukle, filter_cfg=dict(filter_empty_gt=False, min_size=1))))
dogrulama = kok + 'veri/halmstad_dog.json'
val_dataloader = dict(dataset=dict(ann_file=dogrulama))
test_dataloader = dict(dataset=dict(ann_file=dogrulama))
val_evaluator = dict(ann_file=dogrulama)
test_evaluator = dict(ann_file=dogrulama)
optim_wrapper = dict(optimizer=dict(lr=base_lr))
train_cfg = dict(max_epochs=max_epochs, val_interval=1, dynamic_intervals=None)
param_scheduler = [dict(type='CosineAnnealingLR', eta_min=base_lr * 0.1, begin=0, T_max=max_epochs, end=max_epochs, by_epoch=True, convert_to_iter_based=True)]
custom_hooks = [
    dict(type='YOLOXModeSwitchHook', num_last_epochs=num_last_epochs, priority=48),
    dict(type='SyncNormHook', priority=48),
    dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0001, update_buffers=True, priority=49),
    dict(type='CheckpointHook', interval=1000, by_epoch=False, max_keep_ckpts=2, save_last=False)]
