# H2OmniX 01–05 · Uygun anı seçmek ve önceden onaylamak

**V1.6, ilk 20 fırsatın 10’unda uygun anı seçti. Bu 10 anda da ham tahmin 1,50 °/s sınırının üzerindeydi.** Hiç ölçüm önerisi çıkmadı. Başlangıcı 50 farklı konuma kaydırdığımızda da V1.6 hiçbir doğru ön onay üretmedi. Buna karşılık her kaydırmada uygun an seçiminde V1.4’ü geçti. Sonuç, zaman sıralamasındaki gelişmenin harekete sayısal bir üst sınır koymak için tek başına yetmediğini gösteriyor.

Bu, ilk sonuçları bilerek yaptığımız geriye dönük bir duyarlılık kontrolü. Beş seyir ile V1.4 ve V1.6’nın dondurulmuş ayarlarını kullandık. Yalnız yerel CPU çalıştı. Yeni eğitim, eşik araması veya farklı bir karar kuralı uygulanmadı.

[Deneme planı](plan.md) · [Özet](summary.json) · [Tüm başlangıçlar](phases.csv) · [Tek tek seçimler](slots.csv) · [Sensörler](agreement.csv) · [Sıralama](ranks.csv)

## 1 · Başlangıçtaki 173 istek

İsabet için üç koşul aranıyor. Model ölçümden önce izin vermeli, ölçümün RMS açısal hızı 1,50 °/s veya altında kalmalı ve ilk adaydan itibaren ek bekleme en çok 900 ms olmalı. **Uygun an seçimi** son iki koşulun birlikte sağlanmasıdır. Tüm isteklerde bir an seçilir, model o anda ölçüm yapmayı önermeyebilir.

| Ölçüt | V1.4 GRU | V1.6 |
|---|---:|---:|
| Zamanında fırsat | 20 | 20 |
| Uygun an seçildi | 4 | 10 |
| Uygun seçim hem IMU2, hem IMU3, hem IMU1’in son 100 ms hesabında doğrulandı | 4 | 9 |
| Uygun an bulunmasına rağmen başka an seçildi | 16 | 10 |
| Uygun seçimde ham tahmin sınır üstü | 4 | 10 |
| Yalnız ek hata payı nedeniyle duran uygun seçim | 0 | 0 |
| Öneri ve isabet | 0 | 0 |
| İlk fırsata göre hareket azalması | %12,01 | %9,08 |
| Ortalama ek bekleme | 430 ms | 460 ms |

Her iki sürüm aynı dört istekte uygun anı seçti. Altı ek istekte yalnız V1.6 başarılı oldu. On istekte ikisi de uygun anı seçemedi. Öteki 153 istekte iki sınırı aynı anda sağlayan bir aday yoktu. Uygun seçimlerde V1.6’nın ham hız tahminleri 1,535–2,813 °/s arasında, ortancası 1,977 °/s.

Pencere başındaki karar anı t ise hedefler t+2 ile t+11. Tabloda her sürüm için aynı **on aday** üzerinden fırsat sayıldı. V1.6 en geç dokuzuncu adayı seçebilir. İstek 02/1819’da yalnız onuncu aday uygun olduğu için V1.6’nın erişebildiği fırsat sayısı 19. Önceki karşılaştırmadaki 20 fırsatlık ortak payda korundu. V1.4 ve V1.6 seçimleri toplam 173 isteğin 30’unda aynı hedef bloğuna denk geldi.

## 2 · Geçmiş hareket ne kadar bilgi veriyor?

İstek geldiği anda yalnız son 20 tamamlanmış bloğu verdik. İki hız tahminini ve V1.6’nın sıralama puanlarını, **kimse beklemeye başlamadan önceki** on aday sırasıyla karşılaştırdık. Her isteğin içinde hesaplanan Spearman sıra korelasyonunun ortalamasını aldık. +1 aynı sırayı, −1 ters sırayı gösterir. En iyi aday, hareket büyüklüğü en düşük olan. Eşit sıralara ortalama sıra verildi.

| Başlangıçtaki çıktı | 173 istekte ortalama korelasyon | 20 fırsatta ortalama korelasyon | 20 fırsatta en sakin anı ilk sıraya koydu | 20 fırsatta ortalama mutlak sıra farkı |
|---|---:|---:|---:|---:|
| V1.4 hız | −0,104 | −0,010 | 3 | 3,30 |
| V1.6 hız | +0,322 | +0,464 | 9 | 2,00 |
| V1.6 sıralama | +0,300 | +0,365 | 6 | 2,37 |

Bu karşılaştırma on adayın tümüyle yapılır. V1.6 ilk sıralama puanını doğrudan son seçim olarak kullanmaz. Her adımda bir yeni blok alabilir, beklemenin avantajını tekrar hesaplar ve dokuzuncu adaya kadar durur. Son seçilen anın on hedef arasındaki ortalama gerçekleşen hareket sırası, 20 fırsatta V1.4 için 5,95 ve V1.6 için 4,30. Sıralama ile ön onay farklı sonuçları ölçüyor.

## 3 · Sakinlik ne zaman başlıyor?

[Olay tablosunda](events.csv) iki zaman ölçeği ayrı tutuldu. Sakin bloğa k dersek son erken karar k−2 sonunda verilebilir. k−1 hazırlık bloğu, k ise hedefin kendisi. k−2 sonunda k−1’in ve k’nın gözlemleri henüz yok.

- Süreye bakılmadan 21 istekte en az bir sakin blok vardı. Birinde ilk uygun blok 927,78 ms sonra geldi. Geriye zamanında 20 fırsat kaldı.
- Bu 20 istekteki ilk uygun hedefin iki blok öncesinde bir kez, bir blok öncesinde iki kez sakinlik gözlendi. Bunlar kararın alınabileceği son andaki ve hazırlık sırasındaki gözlemlerdir. Hedef seçimi gerçekleşmiş gibi sayılmadılar.
- Son erken karar bloğunun bitiminden hedefin **ilk örneğine** kadar ölçülen aralık 99,90–140,15 ms (ortanca 110,46 ms), hedefin **son örneğine** kadar 170,48–227,74 ms (ortanca 205,43 ms). Yaklaşık 200 ms hedef bloğunun tamamlanmasına karşılık geliyor. İşlemci veya cihaz hazırlık gecikmesi burada ölçülmedi.
- On aday içinde yalnız bir sakin bloğu olan istek sayısı 21’de 12, zamanında fırsat bulunan 20’de 11. Sürekli kayıtta pencerenin sol ve sağ komşularını da kontrol ettik. Zamanında fırsat bulunan 20 isteğin **10’unda** pencereye değen en uzun sakin dönem yalnız bir bloktu. Örneğin 01/569’da tek sakin aday, pencere dışında başlayan üç blokluk sakin dönemin sonu. 05/1469’da iki ayrı, birer blokluk sakin dönem var. Bu süreler bir öngörülebilirlik üst sınırı vermez.

## 4 · Üç sensör ve zaman damgaları

Önceki değerlendirmedeki gibi IMU1’in on ardışık örnekli bloklarını kullandık. Diğer sensörlerde blokların ortalama zamanını eşleştirdik. En yakın ortalama zaman en çok 60 ms uzaktaysa eşlemeyi kabul ettik. İkinci ve üçüncü IMU model girdisine girmedi.

20 isteğin ilk uygun hedeflerinin tamamı her iki ek sensörle eşleştirilebildi. IMU2’de 18, IMU3’te 17, üçünde aynı anda 17 hedef sınır içindeydi. İstek boyunca daha sonraki uygun anları da sayınca 18 istekte en az bir ortak uygun an vardı. İlk uygun an için en büyük mutlak merkez farkı IMU2’de 34,56, IMU3’te 19,42 ms. Eşlenen kayıtları tam eşzamanlı kabul etmiyoruz.

[Örnekleme tablosu](timing.csv) kümelenmiş zaman damgalarını gösteriyor. İlk IMU’nun beş seyrinde ardışık örnek farklarının seyir başına ortancası 0,96–1,33 ms, 99. yüzdeliği yaklaşık 40 ms. Birbirini izleyen on örnekli blokların bitişleri arasındaki ortanca fark ise yaklaşık 104–107 ms. İlk uygun 20 hedefte on satırın ilk ve son zamanları arasındaki aralık 69,98–117,55 ms. Bu ölçüler kayıt zamanlarına aittir. Donanımın fiziksel örnekleme anı ile kayıt anını buradan ayıramıyoruz.

Ek denetimde aynı bitiş anını koruyup (bitiş − 100 ms, bitiş] aralığındaki tüm örneklerle RMS’yi tekrar hesapladık. IMU1’de tam zaman aralığı bulunan 8.658 bloğun 6.562’sinde örnek sayısı ondan farklıydı. Sınırın hangi tarafında olunduğu yalnız altı blokta değişti. İlk uygun 20 hedefin 19’u bu hesapta da uygundu. Değişen 02/1769 isteğinin 1777 numaralı bloğu on satırla 1,494 °/s, 100 ms’deki 13 satırla 1,546 °/s. IMU2 ve IMU3 de bu noktada sınırı aştı. Alternatif hesap kararları değiştirmedi, yalnız işaretlerin duyarlılığını kontrol etti.

## 5 · Başlangıcı birer blok kaydırırsak

Her seyirde ilk karar 19 + faz numaralı blokta ve sonraki istekler 50 blok arayla başladı. Fazlar 0–49. Her seyir ve fazda hata belleği sıfırlandı. Diğer tüm ayarlar sabit. Penceresi tamamlanan 8.513 farklı başlangıç denetlendi. Süre sürekliliği kontrolü hiçbirini dışlamadı. Aynı seyrin farklı başlangıçları büyük ölçüde aynı hareketleri kapsar.

| 50 fazda en düşük / ortanca / en yüksek | V1.4 GRU | V1.6 |
|---|---:|---:|
| İstek | 168 / 169 / 173 | 168 / 169 / 173 |
| Zamanında uygun fırsat | 17 / 21 / 28 | 17 / 21 / 28 |
| Uygun an seçimi | 1 / 4 / 9 | 6 / 10 / 18 |
| Diğer iki sensör ve 100 ms kontrolüyle de doğrulanan uygun seçim | 1 / 4 / 7 | 4 / 8 / 14 |
| Hareket azalması | %5,56 / %13,52 / %21,36 | %4,97 / %11,63 / %21,51 |

V1.6, **50 fazın tamamında** hem uygun an sayısında hem üç sensör ve 100 ms kontrolünden birlikte geçen seçim sayısında öndeydi. Ortalama hareket azalmasında 21 fazda önde, 29 fazda geride kaldı.

**Yanlış öneri denetimi** — [Öneri kayıtları](approvals.csv) faza göre tekrarlanan aynı hedefleri gösteriyor. V1.6, 23–30 arasındaki sekiz fazın her birinde tek bir öneri verdi. Hepsi aynı 02/102 hedefindeydi ve yanlıştı. Bu hedefte ham tahmin 1,004, üst tahmin 1,242, gerçekleşen IMU1 değeri 17,209 °/s. IMU2 ve IMU3 de 19,520 ve 16,958 °/s ölçtü. Diğer 42 fazda hiç öneri çıkmadı. V1.4’ün 16–20 fazlarındaki beş doğru önerisi tek bir 04/41 hedefine, 5 ve 6 fazlarındaki iki yanlış önerisi tek bir 05/77 hedefine aittir. Bunlar ayrı deniz olayları olarak sayılamaz.

## Tekrar üretim

[Hazır anonim hareket dizileri](blocks.npz) ile takım klasöründe çalıştırın.

```bash
python3 -B -m unittest tests.test_predictability16
python3 -B -m training.predictability16
python3 -B -m training.validate_predictability16
```

[Hesaplama betiği](../../../training/predictability16.py) dondurulmuş model ve yapılandırma özetlerini denetler. Yalnız 01–05 verilerini okur. İlk fazda bütün 173 zaman seçimi ve onay iki sürümde de kayıtlı kararlarla eşleşti. [Akış karşılaştırmasında](streaming.json) tek tek blok vererek gerçek uygulama arayüzünü çalıştırdık. İki sürümün her birinde 8.513 zaman seçimi ve onay, istek bazlı tekrarla eşleşti. Ham ve üst tahminlerin en büyük mutlak farkı bu ortamda sıfırdı. Farklı sayısal kütüphaneler yuvarlamayı değiştirebilir.

Ham kayıtları elinde bulunduranlar [üretim betiğini](../../../training/build_predictability16.py) üç IMU’nun 01–05 dizilerinin bulunduğu klasörle çağırabilir. Dosyalar örneğin `1-imu1.npy` ve `5-imu3.npy` isimleriyle beklenir. Kaynak SHA256 değerleri denetlenir.

```bash
python3 -B -m training.build_predictability16 KAYNAK --out run/predictability16
python3 -B -m training.predictability16 --folder run/predictability16 --write
```

**Kaynak** — Matko Batoš ve Đula Nađ, [DMIAN, H2OmniX ASV](https://huggingface.co/datasets/matkodu/dmian-dataset/tree/2b26499bfd121d593760a967046e34332720411d/test), [Apache 2.0](../../DMIAN-APACHE.txt). [Önceki birim varsayımları](../../../NOTICE.md) geçerli. Ek dosyada mutlak saat, konum ve ham kayıt yok. Türetilen diziler bağıl blok zamanları, jiroskop vektör ortalamaları, RMS değerleri, zaman farkları ve örnek sayıları içeriyor. Kaynak sahibinin onayı ima edilmez.
