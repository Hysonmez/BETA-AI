# STABIL V2.0 · Kısa süreli sakinleşme tahmini

[Kararları tek tek incele](../../STABIL-V20.html) · [Karşılaştırma tablosu](study/compare.csv) · [Ham kararlar](study/primary/requests.csv) · [Kontrol sonuçları](audit.json)

**H2OmniX’te erken öneri sayısı arttı. Başka bir teknede aynı kazancı göremedik.** Bu sürüm yerel CPU üzerinde kaydedilmiş ölçümleri sırayla işleyen bir geliştirme sürümüdür. O1 üzerinde V2.0 testi yapılmadı. Ölçülen büyüklük jiroskop açısal hızının kareli ortalamasının kareköküdür (RMS). Başka bir sensörün doğruluğunun arttığı gösterilmedi.

## Ne değişti?

1. **Zamanlama ve onay ayrıldı.** Eski zamanlayıcı, pasif kayıt için seçtiği anı o anda işaretler. Bu işaret ayrı bir ölçüm başlatmaz. Daha önce olumsuz karar erken verilmişse ve hareket yüksekse kalan adaylar incelenebilir. Geçiş önerisi eski zamanlayıcıdan önce de gelebilir. İlk olumlu karar kesindir. Eski yöntemin dört iç kararının sonuçları kendi hedeflerinde kapanır.
2. **Kısa sakinleşme ayrı bir tahmin görevi oldu.** Her adımda yalnız son 200 örnek görülür. Altı eksen üzerindeki 100, 50 ve 20 ms ölçekli ortalamalar, yönler ve hareket değişimleri iki ağda işlenir. Ağlar dönme hızını, dağılım genişliğini, eşik altı olasılığını ve eğitimde dört hareket vektörünü tahmin eder. Bir ağda 95.279 eğitilebilir parametre bulunur.
3. **Tek bir olumsuz tahmin yeni yolu engellemiyor.** Wave modeli eski yolda kalır. Yeni yol, son 20 bloğun ortanca RMS değeri en az 3 °/s ve son blok en çok 6 °/s iken çalışır. Geçiş ağı, kısa geçmiş modeli ve eski altı eksenli modelin ağırlıkları sırasıyla %20, %60 ve %20. Birleşik puan en az 0,62 ve birleşik merkez artı 0,103 °/s deneysel pay en çok 1,50 °/s olmalı. Puan, gerçek başarı olasılığı olarak yorumlanmamalı.
4. **Zaman sınırı korundu.** İlk aday için 0–199 arası gözlem, 200–209 hazırlık, 210–219 hedef. Son adayda bu aralıklar 80 örnek ilerler. Dokuz aday ve 900 ms sınırı var. 100 Hz nominaldir. Hedefler arası süre kaydın saatinden ölçülür. Sürekli akışta karar alındığında aynı olay nesnesiyle yalnız bir kez `take` çağrılabilir. Hazırlık süresi koruması en çok 20 ms işlem bütçesi bırakır.

[Uygulama](../../src/upgrade20.py) · [Eğitim](../../training/fit_transition20.py) · [Kalibrasyon](../../training/policy20.py) · [Deney planı](protokol.md) · [Ek deney](ek-deney.md)

## Nasıl okumalı?

Her hücre doğru / hatalı erken öneri sayısını verir. Öneri gelmemesi doğru tahmin sayılmaz. Eski kayıtları geliştirmede inceledik. DIMDA bir dış seyirdir. 1.268 istek aynı tekneye aittir.

| Yöntem | H2OmniX 01–05, 173 | H2OmniX 12–13, 182 | CANOE, 1.032 | DIMDA, 1.268 |
|---|---:|---:|---:|---:|
| V1.10 | 2 / 0 | 84 / 0 | 533 / 7 | 132 / 2 |
| V2.0 ana deney | 5 / 1 | 85 / 0 | 533 / 7 | 132 / 2 |
| Sıkı onay | 3 / 0 | 84 / 0 | 533 / 7 | 132 / 2 |
| Geçiş ağının oyu çıkarıldığında | 6 / 2 | 84 / 1 | 533 / 7 | 132 / 2 |
| Ek Pohang eğitimi | 5 / 0 | 85 / 0 | 533 / 7 | 132 / 2 |
| Ek Pohang ve açık deniz eğitimi | 5 / 0 | 84 / 1 | 533 / 7 | 132 / 2 |
| Seyreltilmiş ek eğitim | 5 / 2 | 85 / 0 | 533 / 7 | 132 / 2 |

**173 istek.** 1.557 hedefin 35’i uygun. Bunlar 19 ayrı isteğe dağılıyor. V1.10 bunların %10,5’ini, V2.0 ana deney %26,3’ünü yakalıyor. Altı öneriden biri yanlış. İki doğru yeni öneri önceki olumsuz karardan sonra geldi. Yeni ağın oyunu çıkarmak bir fazla doğru ve bir fazla hataya yol açtı. Ağın tek başına genel üstünlüğü kanıtlanmadı. Bu karşılaştırmada diğer iki ağırlık yeniden ölçeklenir, kalibrasyon eşiği ve pay değişmez.

**Bağımsız tekne.** DIMDA’da 674 istekte en az bir uygun hedef var. Yalnız 23’ünde hareket koşulu ile uygun bir hedef çakışıyor. Bu 34 adayın hiçbiri yeni güven ve hız denetimini geçmedi. Aynı 132 doğru ve 2 hatalı öneri eski yoldan geldi. Yeni yola genelleme başarısı atfedemiyoruz.

**Pasif ölçüm.** Akış denetimi 173 işaretin tamamını doğru hedef kapanınca okudu. H2OmniX’te pasif yol ilk ana göre %14,82 hareket azalmasını korur. Öneri vermeyen bir aramanın bittiği anı da ölçüm kabul edersek değişim −%0,11 olur. Bu nedenle pasif kayıt ile yeni erken öneri ayrı raporlanır. İki sayı tek bir cihazda eşzamanlı fayda vaat etmez.

**Ana grup.** [Yerel ölçüm](local/sonuc.json) 3.286 istekte 2.231 doğru, 18 hatalı öneri ve %14,65 hareket azalması verdi. Sadece üç eksenli girdi bulunduğundan yeni yol hiç çağrılmadı. 85 km seyri de 20 doğru, 0 hatada kaldı. Önceden görülen 10 gruptaki toplam 12.496 istekte doğru öneriler 6.433’ten 6.437’ye, hatalar 40’tan 41’e çıktı.

## Başlangıç anı hassasiyeti

Aynı beş kayıtta başlangıcı 500 farklı konuma kaydırdık. 84.005 istek büyük ölçüde örtüşüyor. Aynı seyirde aynı hedef başlangıcı bir kez sayıldığında aşağıdaki sonuçlar elde edildi. Komşu hedefler de örtüşebildiğinden bu sayılar bağımsız saha denemeleri değildir.

| Yöntem | Farklı hedef | Hatalı hedef |
|---|---:|---:|
| V1.10 | 20 | 6 |
| [V2.0 ana deney](primary-shifts/summary.json) | 483 | 158 |
| [Sıkı onay](strict-shifts/summary.json) | 195 | 50 |
| [Ek Pohang](pohang-shifts/summary.json) | 448 | 134 |
| [Ek açık deniz](sea-shifts/summary.json) | 450 | 135 |

Sıkı onayda üç puanın her biri en az 0,50 ve birleşik puan en az 0,75 olmalıdır. Artan yanlış sayısı nedeniyle tüm yeni profiller gözlem amaçlıdır. Donanıma komut vermek için kullanılmamalıdır. Tekneye özel uyum için bir sonraki sınama, güven düzeyini önceden bitmiş hareketlerden güncelleyip farklı teknelerin tamamını tek tek dışarıda tutarak ölçmelidir.

## Veri ve model seçimi

DMIAN 06–09’da ilk %70 eğitim, sonraki %10 geliştirme, son %20 kalibrasyondur. Üç IMU aynı seyrin eşzamanlı ölçümleridir. Kesim saatleri IMU1’den diğerlerine aynen uygulanır. DMIAN 10–11’in ilk yarısı ve ayrılmış CANOE kesitleri de geliştirme ve kalibrasyonda kullanılır. Eski Wave uzmanı 06–09’u gördüğü için ek yola ağırlık ve eşik seçerken Wave kullanılmadı. Yoğun pencerelerdeki tekrarlar bağımsız hareket sayılmaz.

| Eğitim | Tutulan geçmiş | Sert hareketten sakin hedefe geçen pencereler | Kalibrasyon Brier hatası |
|---|---:|---:|---:|
| İlk | 152.510 | 5.680 | 0,025951 |
| Pohang eklendi | 245.810 | 9.748 | 0,025970 |
| Açık deniz de eklendi | 405.097 | 23.214 | 0,026135 |
| Yeni kaynaklar seyreltilerek | 172.652 | [6.166](../../model/v20/thin/fit.json) | 0,026218 |

Düşük hata daha iyidir. İlk üç adayın [seçim kaydında](../../model/v20/selection.json) ilk model küçük farkla önde. Dördüncü aday ek incelemedir. Eğitim turu geliştirme kaybıyla seçilir. İki ağın geçiş tahminleri ortalanır. Ağırlık taraması ve eşik aynı kalibrasyon verisi üzerindedir. 14.473 kalibrasyon adayı içindeki ilk model eşiğini geçen 107 pencerenin dördü hatalıdır. Bunlar yalnız 11 farklı kayıt ve saniye birleşimine ait. Kalibrasyon isabeti genelleme garantisi sağlamaz.

- [Pohang 00–02](sources/pohang.json) daha önce blok özeti kullanılan üç eğitim seyridir. 718.781 ham örnek eklendi.
- [Açık deniz](sources/heave.json) yeni bir eğitim seyridir. 358.795 örnek içerir. On parça tek seyirdir. Ölçüm dosyası derece/s, yardımcı açıklama radyan/s diyor. Açık denizde ikinci yorum sensör aralığını aştığından tablo birimi kullanıldı. Bu yorumun haricî doğrulaması yok. Diğer iki senaryo aynı kaydı paylaşır ve birim belirsizliği nedeniyle dışarıda tutuldu.
- [DIMDA](sources/dimda.json) yalnız dış testte kullanıldı. On bir dosya birleştirilerek her dört tam 400 Hz okuma bir adet 100 Hz örneğe indirildi. Eksik okumaların üzerinden geçilmedi. 650.422 örnek kaldı. [Önceki verilerle tam eşleşme denetimi](sources/overlap.json) kaydedildi.
- [Veri kaynakları ve kullanım koşulları](../../NOTICE.md)

## Tekrar çalıştırma

Takım dizininde NumPy ve ONNX Runtime ile aşağıdaki komutlar çalışır. Eğitilmiş modeller ve konum içermeyen dış test verileri pakettedir. İlk komut hızlı denetimdir. İkincisi altı karar dizisini yeniden üretir. Zaman kaydırma deneyi daha uzun sürer ve yeni bir çıktı dizini ister.

```sh
python3 -B -m training.check_v2
python3 -B -m training.check_v2 --full
python3 -B -m training.phases20 run/offsets20 --jobs 4
bash degerlendir-v20.sh
```

Yeni canlı arayüz `src.upgrade20.Delivery` üzerinden çalışır. Her kapalı blokta `push_imu(seq, end_ns, block, request)` çağrılır. Blok on satır ve altı sütundur. İlk üç eksen °/s, son üç m/s² birimindedir. Saat kaynağı monoton nanosaniyedir. Yalnız `state == "selected"`, `decision == "oner"` ve aynı nesne için anında `take(event)` birlikte geçerliyse öneri kullanılabilir. `passive_target` ve `passive_reading` ayrı kayıt bilgisidir. [Saat sınaması](../../training/clock20.py) sanal saat kullanır.

Yeniden eğitim için PyTorch, ONNX ve orijinal kaynaklar gerekir. DMIAN ve CANOE yolları eski eğitimdeki ham klasörlerdir. POHANG, `pohang00-nav.zip` biçimindeki 00–02 dosyalarını içermelidir. HEAVE değişkeni kaynak ZIP’in yoludur. Her eğitim dizininde kalibrasyon ve çalışma noktası adımlarını tekrarlayın.

```sh
python3 -m training.import_train20 "$POHANG" run/ph
python3 -m training.import_heave20 "$HEAVE" run/sea
python3 -m training.extra20 run/mix run/ph run/sea
python3 -m training.fit_transition20 "$DMIAN" "$CANOE" run/a
python3 -m training.fit_transition20 "$DMIAN" "$CANOE" run/b --extra run/ph
python3 -m training.fit_transition20 "$DMIAN" "$CANOE" run/c --extra run/mix
python3 -m training.fit_transition20 "$DMIAN" "$CANOE" run/d --extra run/mix --thin
for d in run/a run/b run/c run/d
do
  python3 -m training.cal_transition20 "$DMIAN" "$CANOE" "$d"
  python3 -m training.policy20 "$d"
done
python3 -m training.select20 run/a run/b run/c run/selection
```
