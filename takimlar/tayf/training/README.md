# training/

Bu klasör, TAYF sınıflandırıcısının PyTorch mimarisini (`model.py` — `TayfCNN`) içerir.

- **Mimari:** 4 bloklu CNN (`16-32-64-64`), `Conv2d → BatchNorm2d → ReLU → MaxPool2d`,
  `AdaptiveAvgPool2d(1, 1)`, `Dropout(0.3)`, `Linear(64, 9)` — toplam **60 985** parametre.
- **Eğitim verisi:** Kendi RTL-SDR Blog V4 kayıtlarımızdan (2,4 MS/s `cu8`, İstanbul'da 6 konum)
  türetilen 4553 pencere (50 kS/s, 0,5 s, `128×256` normalize log-güç spektrogramı). Ham kayıtlar
  ve eğitim pencereleri repoda paylaşılmaz; yalnızca görülmemiş 2 test konumundan (`konum_A`,
  `konum_B`) seçilen 270 pencere `test-seti/` altındadır.
- **Eğitim ayarları (v2b):** PyTorch (MPS/CPU), `AdamW` (`lr=1e-3`, `weight_decay=1e-4`),
  `CosineAnnealingLR`, 41 epoch, `WeightedRandomSampler` + sınıf ağırlıklı `CrossEntropyLoss`,
  IQ artırma (dairesel kaydırma, ±5 kHz frekans kaydırma, %50 olasılıkla `[5, 30]` dB SNR
  eşitleme, %30 dar DC çentiği) ve pencere bazlı `dBc` `am_ses`/`tasiyici` yeniden etiketlemesi.
- **Dışa aktarım:** ONNX opset 13, sabit giriş `1×1×128×256` (`model/model_v2b.onnx`, 240 KB).
