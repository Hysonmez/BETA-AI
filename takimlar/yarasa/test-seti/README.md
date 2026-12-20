# test-seti/

Jüri Heyeti bu klasördeki dosyalarla modeli çalıştırır (`olcum/README.md`).

## Biçim

- `etiketler.csv`: başlık satırı `dosya_adi,sinif,azimut`, her satırda bir klip.
  `sinif` dört değerden biri olabilir: `drone`, `helikopter`, `ucak`, `arka-plan`.
  `azimut` derece cinsinden gerçek yön (0–359); arka plan kliplerinde boş bırakılır.
- Ses dosyaları 16-bit PCM WAV, 16 kHz, **tek kanal**. Dosya adlarında yalnızca
  küçük harf, rakam ve tire kullanılır.
- Klip süresi 3 saniye; toplam 500 dosyanın altında.
- `siniflar.txt`: bu sette bulunan sınıfların sırası.
- `kaynaklar.csv`: klip başına kaynak, lisans ve özgün dosya yolu.

## Bu setin durumu

Bu set, teslim edilen Faz3 CNN'in değerlendirildiği 54 kliplik **held-out** test
setidir: kamu kayıtlarından ayrılmış, eğitimde kullanılmayan kliplerden oluşur.
18 Aralık 2026'da T3 Gemstone O1 üzerinde TIDL ile makro-F1 **0.9145** (51/54),
doğruluk **0.9444** ölçüldü. Dört mikrofonlu dizi ve azimut kalibrasyonu
yapılmadığı için `azimut` alanı boştur; klipler tek kanaldır. Set model seçimi
sırasında da kullanıldığı için bu sonuç bağımsız bir genelleme tahmini değildir.

| Sınıf | Klip | Kaynak | Lisans |
|---|---|---|---|
| drone | 38 | RW-DAD (Fraunhofer IDMT), 8 kanallı kayıtlardan tek kanal | CC BY 4.0 |
| helikopter | 8 | DroneDetectionThesis | CC0 |
| arka-plan | 8 | DroneDetectionThesis | CC0 |
| ucak | 0 | henüz yok | — |

Uçak sınıfı için lisansı temiz bir sabit kanat İHA kaydı henüz yok. AeroSonic
YPAD-0523 ve ESC-50 yalnızca eğitimde kullanılır; lisansları (NC) nedeniyle
bu sete giremez. Bu nedenle raporlanan makro-F1 üç sınıf üzerindendir.

Klipler eğitim setiyle **çakışmaz**: test dosyaları manifestten çıkarılmadan önce
ayrılmıştır (`training/veri_bol.py`), aynı kayıttan gelen pencereler eğitime
girmez.

## Yeniden üretim

Test seti `training/seti_olustur.py` ile manifestten üretilir; her klipten
3 s'lik bir pencere alınır, en yüksek enerjili kanal seçilir, 16 kHz mono
16-bit PCM yazılır. Seviye değiştirilmez.
