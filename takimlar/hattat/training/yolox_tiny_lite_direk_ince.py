# Hattat — direk ince ayarı: 80 turluk eğitimin en iyi ağırlığından (tur 75), baştan sona mozaiksiz.
# Doğrulama skoru mozaik açıkken 0,03–0,15 arasında dalgalandı, kapanınca 0,29'a çıktı.
_base_ = './yolox_tiny_lite_direk.py'

max_epochs = 30
interval = 3
train_cfg = dict(max_epochs=max_epochs, val_interval=interval)
param_scheduler = [dict(type='ConstantLR', factor=0.05, by_epoch=True, begin=0, end=max_epochs)]
custom_hooks = [
    dict(type='YOLOXModeSwitchHook', num_last_epochs=max_epochs, priority=48),
    dict(type='SyncNormHook', priority=48),
    dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0001, update_buffers=True, priority=49)
]
default_hooks = dict(checkpoint=dict(interval=interval, max_keep_ckpts=2, save_best='coco/bbox_mAP_50', rule='greater'))
load_from = '{{$HATTAT_EGITIM:/root/hattat/egitim}}/direk/best_coco_bbox_mAP_50_epoch_75.pth'
