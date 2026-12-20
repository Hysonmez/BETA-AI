# Azalan hareket kuralının başlangıç anına duyarlılığı

**Bu kuralın tek başına yeni bir ölçüm izni vermesini önermiyoruz.** İlk beş DMIAN seyrinde IMU1 ve olağan beş saniyelik başlangıç dizisiyle 173 istekte bir doğru ve sıfır hatalı öneri çıktı. Aynı sensör kaydında bütün ham örnek başlangıçlarına bakınca 21 ayrı hedefin altısı sınırı aştı. Zamanlayıcıyı kaldırarak yapılan bu sınama çalışan uygulamanın hata oranını ölçmez.

## Sabit denetim

Her adımda aynı IMU’nun yalnız kapanmış son 200 örneği kullanıldı. Onarlı gruplardaki 20 üç eksenli jiroskop RMS değerinin medyanı en az 3,00 °/s, son dört değer kesin azalan ve sonuncusu en çok 1,50 °/s olmalı. Aynı geçmişteki 10 Hz vektör ortalamalarından Wave’in ilk tahmini en çok 1,50 °/s olmalı. Son 80 jiroskop örneğinde kısa modelin tahmini en çok 1,50 °/s ve skoru en az 0,50 olmalı. Altı eksenli modelin skoru en az 0,50 ve üst tahmini en çok 1,50 °/s olmalı. Hiçbir eşik yeniden ayarlanmadı.

Sıfırdan başlayan dizide `end` henüz görülmeyen ilk örnektir. Girdi `x[end-200:end]`, hazırlık `x[end:end+10]`, gerçekleşen hedef `x[end+10:end+20]` içindeki jiroskop RMS değeridir. Model sonuca ulaşana kadar hedef değeri okunmadı. Önerilerde son gözlenen örnekle hedef başlangıcı arasındaki kayıt süresi 98,455–140,752 ms idi. Hesaplama süresi bu ölçüme dahil değildir.

| Kaynak | Olası an | Standart fazda öneri / hata | Tüm fazlarda öneri / hata | Çakışan hedef kümesi / hata içeren küme |
|---|---:|---:|---:|---:|
| DMIAN 01–05, üç IMU | 256.746 | 7 / 1 | 78 / 33 | 9 / 7 |
| DMIAN 06–09, üç IMU, son %20 | 116.847 | 2 / 0 | 28 / 4 | 1 / 1 |
| DMIAN 10–11, üç IMU | 89.730 | 0 / 0 | 0 / 0 | 0 / 0 |
| DMIAN 12–13, üç IMU | 272.543 | 0 / 0 | 7 / 0 | 1 / 0 |
| CANOE, 6 kesit | 773.126 | 1 / 1 | 4 / 1 | 1 / 1 |
| Toplam | 1.508.992 | 10 / 2 | 117 / 38 | 12 / 9 |

Standart fazda `end` 10’un katıdır. Tüm fazlar standart fazı da içerir. [Aşama sayımları](scan.csv) içinde −1 bütün fazların toplamıdır. 4.387 an ilk hareket koşullarını, 554’ü ayrıca Wave’i, 432’si kısa modeli, 117’si son koşulu geçti. [Öneri dökümü](offers.csv) her önerinin puanlarını ve gerçekleşen hedefini içerir.

## Neden hata oluşuyor?

- DMIAN-02 IMU2’de `end=8770` için 1,405 °/s ölçüldü. Bir örnek ileride hedef 1,991 °/s’ye çıktı. `end=8777` için kural hâlâ onay verirken hareket 7,798 °/s’ye yükseldi. Aynı zamanda diğer iki IMU’da 7,513 ve 7,291 °/s ölçüldü. Hareketin kısa süreli azalması, hazırlık sonrasında yeniden yükselmesini dışlamıyor.
- Standart fazda da DMIAN-05 IMU2 `end=10060` için üst tahmin 1,169, gerçekleşen 1,680 °/s idi. CANOE 20-18-07 `end=42480` için üst tahmin 1,432, gerçekleşen 1,531 °/s idi.
- [Diğer IMU’ları kullanarak sonradan denetimde](witness.csv) 37 DMIAN hatasının 31’inde üç sensör de aynı anda sınırı aştı. Her karşılaştırmada en yakın zaman merkezine sahip on gerçek örnek seçildi. En büyük merkez farkı 9,554 ms idi. Bu ek ölçümler karar girdisi olmadı.

## Örtüşme ve sınırlar

[Başlangıç deneyi](launch.csv) her 310 örnekli istekte ilk geçen adımı alır. Dokuz aday 10’ar örnek aralıklıdır. Başlangıçları 500, 10 veya bir ham örnek kaydırmak, aynı hedefleri birçok kez sayabilir. Örneğin ilk beş seyirde IMU1’in 100 ms kaydırmalı 8.513 isteğinde 18 onay çıktı. Bunlar yalnız iki ayrı hedefti. Ham örnek kaydırmalarında yine IMU1 için 181 onay ve 46 hata, tekilleştirilince 21 hedef ve altı hataya karşılık geliyor.

[Aynı seyrin zaman aralıkları kesişen hedefleri](episodes.csv) sensör ayrımı yapmadan zincirleme birleştirildi. Kümeler betimleyicidir. Üç IMU aynı hareketi ölçer. Komşu anlar ve kümeler bağımsız deney sayılamaz. 06–09’un son %20’sinde geçmiş ve hedefin tamamı her sensörün bu bölümünde kaldı. 06–11 önceki eğitim veya kalibrasyonla ilişkili, diğer seyirler de önceki çalışmalarda incelenmişti. Yeni bir kör doğrulama yapılmadı.

## Yeniden üretme

[Denetim betiği](../../../training/challenge110.py) [kaynak ve model özetlerine](manifest.json) karşılık gelen yerel DMIAN ve CANOE arşivlerinden çalışır. Ağa veya karta bağlanmaz. Dosyalarda ham veri, GPS veya mutlak saat yoktur. Kaynak ve lisans bilgileri [proje bildirimlerinde](../../../NOTICE.md) yer alır.

```sh
python -m training.challenge110 ../../../bahrirota-stabil-v11/STABIL/run/dmian ../../../bahrirota-stabil-v16/lab/waves --out run/challenge110
```
