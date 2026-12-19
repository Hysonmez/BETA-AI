# model/

Kartta çalışan derlenmiş model (TIDL 11_00_06_00, 8-bit, giriş 512×512).

- `model/model_best.onnx`: Eğitilen DeepLabV3+ MobileNetV2 modeli. Son büyütme katmanı
  (`/decoders.0/upsample2/Resize`) çıkarılmıştır: model 128×128 sınıf haritası (1×1×128×128, uint8) verir,
  betikler bunu en yakın komşu yöntemiyle görüntü boyutuna büyütür. İki Resize katmanı birlikte C7x
  üzerinde çalıştığında kartta doğruluk düşmekteydi (82 doğrulama görüntüsünde mIoU 0,79); bu hâliyle
  kart ve PC aynı sonucu verir (mIoU 0,829, 38 FPS).
- `artifacts/`: TIDL hızlandırıcısı için derlenmiş dosyalar.
- `param.yaml`: Ön işleme ve çalışma ayarları.
