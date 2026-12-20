# Ölçüm bittikten sonra kayıt etiketi

**Önceden ölçüm izni veremediğimiz durumlarda, sürekli veri kaydeden bir teknede hangi örnekleri sonradan incelemeye ayırabiliriz?** Bu özellik, ölçümden sonra kullanılabilen ek bir hareket etiketi üretir. Komut vermez. Erken öneri sayısı değişmez.

[Recorder](../../../src/observed16.py) bir kez seçilen isteği ve hedef sıra numarasını saklar. Yalnız o blok bittiğinde, IMU1’de gözlenen RMS açısal hız en fazla 1,50 °/s ve ilk adayın bitimine göre ek süre en fazla 900 ms ise kaydı işaretler. Geç, eksik ve geçersiz bloklara izin vermez. Başka bir an arayamaz. V1.1’deki birden fazla Doppler paketini sonradan sıralama deneyi ayrı bir soruyu inceler.

## H2OmniX’te sonuç

| Seyir | Zaman seçimi | İşaretlenen | Ek iki IMU da doğruladı | Uyumlu DVL paketi | İstekten gözlem sonuna |
|---|---|---:|---:|---:|---:|
| 01–05 | İlk fırsat | 5 | 4 | 1 | 199 ms |
| 01–05 | V1.4 | 4 | 4 | 2 | 629 ms |
| 01–05 | V1.6 | 10 | 9 | 2 | 659 ms |
| 12–13 | İlk fırsat | 118 | 115 | 62 | 200 ms |
| 12–13 | V1.4 | 125 | 118 | 69 | 492 ms |
| 12–13 | V1.6 | 128 | 123 | 69 | 406 ms |

İlk beş seyirde üç IMU’nun birden sınır içinde kaldığı zamanında fırsat sayısı 18. V1.6 bunlardan 9’unu, V1.4 ve ilk fırsat 4’er tanesini işaretledi. V1.6’nın ek bir etiketinde üç IMU anlaşamadı. **V1.6’nın bu gruptaki erken öneri sayısı hâlâ sıfır.**

IMU2 ve IMU3 doğrulamada kullanılır ve aynı teknededir. DVL sütununda, ilk paketin seçilen bloğa yetişmesi, ilk fırsatın paketinden en fazla 900 ms sonra gelmesi ve paket öncesi hareketin de sınır içinde olması aranır. 01–05’te V1.6’nın işaretlediği on bloktan ikisi bütün koşulları sağladı. Bu gösterge paketin gerçek hız hatasını ölçmez. [Referans hız hatası ayrıca ölçüldü.](../benefit/README.md)

İlk raporlanan beş seyri gördükten sonra eklenen bu inceleme keşifseldir. İleriye dönük bir performans iddiası yoktur. Bağımsız test için yeni tekne, eşzamanlı doğruluk referansı ve kaydın kullanılacağı gerçek sensör gerekir.

[Plan](plan.md) · [Özet](summary.csv) · [Tüm istekler](requests.csv) · [Denetim kodu](../../../training/observed16.py)

```sh
python3 -B -m training.observed16 --out run/observed16
```
