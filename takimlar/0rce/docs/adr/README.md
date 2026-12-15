# Mimari Karar Kayıtları (ADR)

Her karar: bağlam → karar → gerekçe → sonuçlar. Kararlar geri alınabilir; değişirse yeni ADR açılır.

| No | Karar | Durum |
|---|---|---|
| [0001](0001-runtime-python-numpy-ort.md) | Kart üzerinde runtime: Python 3.10 + numpy + sistemdeki onnxruntime; `requirements.txt` boş | Kabul |
| [0002](0002-test-set-format.md) | Test seti biçimi: `ornekler/*.csv` pencereleri + `etiketler.csv` + `siniflar.txt` | Kabul |
| [0003](0003-tidl-friendly-architecture.md) | TinyMotionNet: NCHW `[1,6,1,128]`, Conv(1×k); havuzlama TIDL derleme sonucuna göre seçilir | Kabul (x86 derleyici raporu: 11/11 düğüm C7x, MaxPool(1,2) kabul edildi; v2'de 14/14; kartta doğrulanmadı) |
| [0004](0004-dataset-and-taxonomy.md) | Veri: UAV-FD (CC BY 4.0), uçuş bazlı ayrım; sınıflar normal / anormal titreşim / darbe | Kabul |
| [0005](0005-backend-policy.md) | Backend politikası: TIDL öncelikli, CPU'ya geçiş yalnızca açık bayrakla ve raporlanarak | Kabul |
| [0006](0006-model-selection-rule.md) | Final model seçim kuralı (sonuçlardan önce sabitlendi) | Değiştirildi (0007) |
| [0007](0007-mounting-constrained-robustness.md) | Montaja göre kısıtlı dayanıklılık şartı | Kabul |
| [0008](0008-damage-severity-head.md) | Hasar şiddeti başlığı (ön kayıt) | Kabul, uygulandı (`tmn-w-375hz-dcyf-sev-v2`; test macro F1 0,801; sapmalar ADR'nin "Sonuç" bölümünde) |
| [0009](0009-device-baseline-learning.md) | "Öğren ve izle": etiketsiz cihaz tabanı (ön kayıt) | Kabul, uygulandı (bands öznitelikleri; seçim kuralı değiştirildi, ayrıntı "Sonuç" bölümünde) |
| [0010](0010-confidence-calibration.md) | Güven kalibrasyonu (ön kayıt) | Kabul, uygulandı (çevrimdışı analiz) |
| [0011](0011-fault-isolation-research.md) | Arızalı motorun konumu, araştırma (ön kayıt) | Tamamlandı: eşik altı, sınırlama |
| [0012](0012-board-day-adaptation.md) | Kart günü uyarlaması: jüri modeli / demo modeli ayrımı | Kabul, uygulandı (araçlar; gerçek kart kaydı yok) |
| [0013](0013-remote-board-demo.md) | Uzaktan erişim kartında demo: öz-test uyarımı, etiketli enjeksiyon | Kabul, uygulandı (simülasyon; kartta ölçülmedi) |
| [0014](0014-service-mode.md) | Ürün modu: servis, MAVLink telemetrisi, kalite kapısı | Kabul, uygulandı (ARM64 konteynerde; kartta denenmedi) |
| [0015](0015-event-level-evaluation.md) | Olay düzeyinde değerlendirme (ön kayıt) | Tamamlandı: test 117 s'de 8 yanlış alarm, tespit 4/4 |
| [0016](0016-alarm-persistence.md) | Alarm kalıcılığı seçimi (ön kayıt) | Tamamlandı: varsayılan 6 pencere; test yanlış alarm 3, hafif hasarda tespit 4,7–4,9 s |
| [0017](0017-alarm-voting.md) | "n pencerenin k'sı" oylamalı alarm kuralı (ön kayıt) | Tamamlandı: seçim verisinde üstünlük yok, mevcut kural kaldı, test çalıştırılmadı |
| [0018](0018-external-validation-dronepropa.md) | Dış doğrulama: DronePropA (ön kayıt) | Tamamlandı: sıfır atış başarısız (AUROC ≈ 0,48) |
| [0019](0019-external-validation-matched-chain.md) | Dış doğrulama: eşlenmiş sensör zinciri ve etiketsiz uyarlama, DronePropA SP2 (ön kayıt) | Tamamlandı: eşlenmiş zincirde sınıflandırıcı yine şans düzeyinde (AUROC 0,45); öğren ve izle SP2'de 0,89, SP1'de 0,64, oturum karışıklığı dışlanamadı |
| [0020](0020-in-domain-statistical-rigour.md) | Test dışı istatistiksel sağlamlık: LOMO, OOF alarm seçimi, darbe stres, şiddet kontrolleri, DLPF, boşta marjı (ön kayıt) | Tamamlandı (ADR-0020 kapsamında tohum 1; LOMO sınıflandırma tohum 2–3 sonradan ADR-0022 (B) ile, tohum ortalamalarının ortancası 2 sınıf 0,7327): test 0,9249 LOMO aralığının üstünde (resmî tanım 0,37–0,74; 2 sınıf görünümü, ön kayıtsız, 0,48–0,84); OOF'ta (6, 3) bütçeyi aşıyor, varsayılan değişmedi; test kullanılmadı |
| [0021](0021-generalisation-lomo.md) | Motorlar arası genellemeyi iyileştirme denemesi: AdaBN, uçuş düzeyi artırım, mixup (LOMO, ön kayıt) | Tamamlandı: üç aday da kuralı geçmedi, jüri modeli değişmedi; test kullanılmadı |
| [0022](0022-lomo-classical-baseline.md) | Klasik taban LOMO'da, CNN tohum 2–3 ve test tahminlerinin uçuş dökümü (ön kayıt) | Tamamlandı: RF ↔ CNN kurala göre fark yok (2 sınıf ortanca 0,7734 ↔ 0,7399), ikincil göstergeler RF yönünde; CNN tohum ortalamalarının ortancası 0,7327 |
| [0023](0023-ardupilot-sensor-chain.md) | Eğitim süzgecini kopyalayan canlı sensör zinciri (`--sensor-chain`, ön kayıt) | Tamamlandı, olumsuz kart sonucu: öykünmede (kart ölçümü değil) `ardupilot-1125` 0,79 → 0,9031, kural 1'i geçti; `ardupilot-375` 0,6204, geçmedi. Kart denetimi (2026-12-15) kural 2'yi geçmedi (3 FIFO sıfırlaması + 1 okuma hatası; süreç CPU'su %68,2 ↔ `dlpf` %31,6); varsayılan `dlpf` kalır |
| [0024](0024-evidence-accumulating-alarm.md) | Kanıt biriktiren alarm (EWMA / CUSUM), 3 tohumlu OOF seçimi (ön kayıt) | Tamamlandı, olumsuz: 58 adaydan hiçbiri bütçeye uymadı, varsayılan (6, 3) kaldı, test çalıştırılmadı; EWMA / CUSUM isteğe bağlı kip |
| [0025](0025-tidl-scaling.md) | TIDL ↔ CPU kesişimi: model genişliği × statik batch (ön kayıt) | Tamamlandı: 12/12 sonda derlendi ve kartta ölçüldü (2026-12-15); kesişim var, batch 1'de ×2'de (1,61 MMAC/pencere). Jüri modeli (0,94 MMAC) kesişimin altında, batch 1'de CPU daha hızlı; batch 32 çıktıları CPU ile tutmuyor (bilgi amaçlı) |
| [0026](0026-wide-model-accelerator.md) | Hızlandırıcıyı haklı çıkaran geniş model: E09w2 (32-64-128) ve E09w4 (64-128-256), 3 tohum (ön kayıt) | Tamamlandı, olumsuz (kart dışı): (A) ikisi de geçti (val macro F1 3 tohum ort. 0,9293 / 0,9314 ↔ E08yfw 0,9186; sağlamlık eşiklerin üstünde), (C) ikisi de geçmedi (emüle INT8 ↔ FP32 argmax uyumu 0,9574 / 0,9767 < 0,99; jüri modeli 0,9922; 1 alt-graf, 11/11 düğüm C7x). Model klasörü eklenmedi, jüri modeli değişmedi; test kullanılmadı. Kart betiği yalnızca bilgi amaçlı |
| [0027](0027-sensor-chain-v2.md) | Sensör zinciri v2, `ardupilot-1125`: kaynaşık ham boşaltma yolu, boşaltma başına 2 `ioctl`, FIFO olay günlüğü, kartta SPI × boşaltma ön koşusu (ön kayıt) | Kabul; yalnızca kart dışı: E1 bit eşitliği simülatörde geçti (ADR-0023 öykünme 0,9031 v2'ye taşınır); E2 profil (simülatör, kart değil) Python CPU / giriş örneği v2/v1 0,403 (Mac) / 0,405 (ARM64 konteyner). Kart denetimi yapılmadı; varsayılan `dlpf` |
| [0028](0028-int8-calibration-grid.md) | ADR-0026 adayları için INT8 kalibrasyon ızgarası: aday başına sabit 6 hücre (G0 = ADR-0026 ayarı, yeniden üretim kontrolü; G1 daha çok kalibrasyon karesi/yinelemesi; G2 + kanal başına ağırlık; G3/G4 karma 16 bit; G5 tam 16 bit), S1 (`val_emul_258`) seçimi, S2 tek bakış (ön kayıt; ADR-0026'nın olumsuz sonucundan sonra tasarlandı) | Tamamlandı, olumsuz (kart dışı): 12 hücrenin hiçbiri S1'de 0,99 uyuma ulaşmadı (en iyisi G0: 0,9574 / 0,9767; G1–G5 daha düşük, tam 16 bit dahil); S2'ye adaylar için bakılmadı. Model klasörü eklenmedi, jüri modeli değişmedi; test kullanılmadı. Bilgi: jüri modeli S1 0,9922, S2 0,9882 |
