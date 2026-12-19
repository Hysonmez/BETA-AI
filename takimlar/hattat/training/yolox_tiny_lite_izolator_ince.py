# Hattat — izolatör ince ayarı: 36 turluk eğitimin en iyi ağırlığından, baştan sona mozaiksiz.
# İlk eğitimde doğrulama skoru asıl mozaik kapandıktan sonra yükseldi (tur 28: 0,33 -> tur 36: 0,544)
# ve son turda hâlâ artıyordu; bu ayar o evreyi uzatır.
_base_ = './yolox_tiny_lite_izolator.py'

max_epochs = 20
interval = 2
train_cfg = dict(max_epochs=max_epochs, val_interval=interval)
# İlk eğitimin son evresindeki öğrenme oranı (base_lr * 0.05) sabit
param_scheduler = [dict(type='ConstantLR', factor=0.05, by_epoch=True, begin=0, end=max_epochs)]
custom_hooks = [
    # num_last_epochs = max_epochs: mozaik ve RandomAffine ilk turdan itibaren kapalı, L1 kaybı açık
    dict(type='YOLOXModeSwitchHook', num_last_epochs=max_epochs, priority=48),
    dict(type='SyncNormHook', priority=48),
    dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0001, update_buffers=True, priority=49)
]
default_hooks = dict(checkpoint=dict(interval=interval, max_keep_ckpts=2, save_best='coco/bbox_mAP_50', rule='greater'))
load_from = '{{$HATTAT_EGITIM:/root/hattat/egitim}}/izolator/best_coco_bbox_mAP_50_epoch_36.pth'
