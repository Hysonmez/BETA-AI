# Tam hazırlık süresiyle altı eksen deneyi

Jiroskop ve ivmeölçerin son 80 ham örneğini birlikte kullandık. Karar ile ölçüm hedefi arasında 10 ham örneği boş bıraktık. Böylece erken öneri koşulunu koruduk. Eğitimde üç ayrı IMU'nun kesitleri ayrı örnekler olarak yer aldı. Çıkarım sırasında tek IMU kullanıldı. [Plan](plan.md) · [Seçim tablosu](choice.json) · [Kart sonucu](o1/summary.json) · [Tüm kararlar](o1/trace.csv)

Her biri 28.431 parametreli iki model DMIAN 06–09’dan 119.149 eğitim penceresi ve 10.891 doğrulama penceresiyle çalıştı. Pencereler örtüşüyor. Bunlar bağımsız seyir sayıları değildir. 1721 ve 1722 başlangıçları sırasıyla 4. ve 3. turdaki ağırlıkları kullandı. Sabit koşulda üst tahmin en çok 1,50 °/s ve tahmini olasılık en az 0,90 olmalı. Doğrulama verisinden seçilen ikinci koşul ortanca tahmin en çok 1,50 °/s ve olasılık en az 0,93. Keşif sütununda 0,50 olasılık kullandık. Her hücrede zamanında doğru ve yanlış öneri sayıları var.

| Grup | Sabit | Doğrulamada seçilen | Keşif |
|---|---:|---:|---:|
| H2OmniX 01–05 | 0 / 0 | 0 / 0 | 1 / 0 |
| H2OmniX 12–13 | 103 / 4 | 102 / 5 | 125 / 8 |
| CANOE 1.032 istek | 269 / 11 | 274 / 13 | 497 / 90 |

Tümünde geç öneri sıfır. **Keşif kuralını kullanmıyoruz.** H2OmniX’teki bir isabet karşılığında CANOE’de 90 hatalı öneri üretiyor. Tam süreli çözüm için dalgalı seyirlerde hem sakin geçiş hem yanıltıcı geçiş örneklerine ihtiyacımız var. [Kısa hazırlık deneyinde](../confirm/README.md) ölçümden önce daha fazla gözlem var. O deneyin sayıları bu tabloya eklenemez.

O1-11 CPU’da tek çıkarım ortancası 6,53 ms, p95 7,00 ms. Aşağıdaki ilk komut yalnız paketlenmiş anonim kesitleri kullanır. Yeniden eğitim ve eşik seçimi için ikinci ve üçüncü komutları ayrı bir çalışma kopyasında çalıştırın. Kaynak dizininde DMIAN 6–9 için her üç sensör, 10–11 için sensör 1 gerekli. Dosya adı örneği `6-imu1.npy`. Kod kaynak özetini denetler.

```sh
python3 -B -m training.high17 --out run/high17
python3 -B -m training.fit_high17 DMIAN_DIZINI --device mps
python3 -B -m training.high17 --cal DMIAN_DIZINI
```
