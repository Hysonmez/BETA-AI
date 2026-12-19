# STABIL V0.9 · Deney raporu

[Çevrimdışı panel](../STABIL-V09.html) · [O1-14 ölçümü](card09/ozet.json) · [Yöntemler](audit09.json) · [Ayrı tekne](external09.json) · [Kaynaklar](../NOTICE.md)

## Hangi durumda tercih edilir?

GRU bekleme maliyeti önemli olduğunda iyi bir seçenek. Eski V0.8, ana testin tamamında daha fazla hareket azalması sağladı. Hızla değişen ikinci platformda GRU anlamlı bir aday oldu. Sabit görev bütçesi orada aşırı kısıtlayıcı. Sistemin bir ölçüm zamanı seçmesi, o ölçümü uygun bulduğu anlamına gelmez. İki çıktıyı ayırıyoruz.

## Ölçüm tanımı

100 Hz jiroskop örneklerinden onarlı bloklar oluşturulur. Girdide üç eksenin ortalaması, hedefte on adet üç eksenli örneğin vektör normlarının kareli ortalamasının karekökü bulunur. Karar bloğu t ise t+1 hazırlık, t+2 ilk ölçüm bloğudur. Zamanlama t+11'e kadar ötelenebilir. Tahmin, şimdi görünen son 20 tamamlanmış bloktan her 100 ms’de yenilenir. Kod gelecekteki gerçekleşmeleri yalnız kararı puanlamak ve bitmiş isteklerin belirsizlik payını güncellemek için kullanır.

Ölçüt = 100 × (1 − seçilen andaki ortalama RMS / ilk andaki ortalama RMS). Pay ve payda tüm istekleri içerir. Her seferin ağırlığı istek sayısına göre değişir. Yüksek hareketli bölümler bu oranı daha fazla etkileyebilir. Sonuç hareket azalmasıdır. Yarışma puanını, araç kontrolünü veya sensörün doğruluk yüzdesini ifade etmez.

## Eğitim ve karar kuralı

Pohang 00–02 ile iki ağı sıfırdan eğittik. 71.787 pencere örtüşüyor. Her girdi 20 × 10 boyutunda. Norm, log ölçek, 1, 2, 4 ve 8 adım gecikmeli iç çarpımlar ve fark normları yönelim değişimlerine dayanıklı öznitelikler sağlar. GRU 24 gizli birim ve 2.842 parametre, TCN ise dört nedensel katman ve 6.250 parametre kullanır. İkisi için de ilk iki tahmine ek ağırlık verdik. TCN 14. ve GRU 15. eğitim turunda seçildi. ONNX dönüşümü aynı örneklerde PyTorch ile doğrulandı.

03 seyrinin ilk yarısındaki 246 istekte en fazla 500 ms ortalama bekleme koşulunda en düşük ortalama RMS değerini veren aday GRU oldu. V0.8'in mevcut kuralı bu bölümde 500 ms filtresini geçemedi. V0.8 daha önce 03'ün tamamını görmüştü. İkinci yarıdaki 246 istek GRU başlangıç güven payına ayrıldı. Seçim ve derleme kayıtları [fit09](fit09.json), [select09](select09.json) ve [model](../model/choice09.json) içinde.

İlk tahmin, kalan tahminlerin en küçüğünden büyük değilse zaman seçilir. Son adımda seçim zorunlu. Seçimin üzerinden iki blok geçtikten sonra öğrenilen mutlak birimli işaretli artıklar son 40 karar boyunca tutulur. En az 10 sonuçla tek taraflı %90 örneklem sırası başlangıç güven payını yalnızca büyütebilir. Bu, sahada %90 güvence sağlamaz. Ölçümün ertelenmeyeceği acil profil de tahmin üretir. Arıza durumunda temkinli eşik yolu devreye girer. Kıyas betiği arızalı tahmini puanlamadan hata verir.

## Aynı karar fırsatları

| Yöntem | Önceki 1.686 | Sonraki 1.600 | Toplam 3.286 | Toplamda bekleme |
|---|---:|---:|---:|---:|
| Anlık hız eşiği | %8,71 | %6,15 | %7,32 | 460 ms |
| Frekans uyumu | %3,82 | %9,32 | %6,80 | 224 ms |
| TCN | %6,65 | %6,11 | %6,36 | 328 ms |
| Hibrit | %9,04 | %8,88 | %8,95 | 256 ms |
| Önceki kararlara uyarlanan seçim | %9,32 | %10,22 | %9,81 | 410 ms |
| V0.8 ve frekans | %8,66 | %10,77 | %9,81 | 339 ms |
| V0.8 | %10,39 | %10,10 | **%10,23** | 404 ms |
| GRU | %8,51 | %10,74 | %9,72 | 278 ms |

Frekans deneyi son iki saniyeye sabit terim ve 0,35–1,75 Hz aralığında 15 sinüs/kosinüs çifti uydurur. Deniz dalga periyodunu kesin olarak belirlemez. Hibrit GRU ve TCN’ye %35’er, doğrusal modele %20 ve frekansa %10 ağırlık verir. Uyarlamalı seçim, her önceki görevde rakip yöntemlerin seçeceği anın gerçekleşmiş maliyetini kullanır ve eski kayıpları 0,90 ile çarpar. Sürekli IMU kaydı gerektirir. Bu iki yöntem araştırma amaçlıdır.

Yeni kesitlerde GRU, anlık eşikten göreli %4,89 daha az hareket seçti. Her seferde 10 istekli 40 bloktan 5.000 eşlenik tekrar örneğinin yaklaşık %95 aralığı %2,64–7,06. V0.8 ile göreli fark %0,71 ve aralık −%0,96 ile +%2,25. Frekans karışımıyla fark da belirsiz. Bu sonuçlardan bütün teknelerde üstünlük çıkarılamaz. [Zaman ayrımı](suffix09.json) 106,95–143,28 saniyedir. Bu dört seferin önceki bölümleri geliştirmede görüldü.

**Eşit ortalama bekleme deneyi.** [Sonradan yapılan inceleme](equal09.json) rakip yöntemlerin iki sabit eşiği rastgele karıştırarak GRU ile aynı ortalama beklemeyi sağlamasına izin veriyor. Aday eşikler sonuçlara bakılarak iyimser biçimde seçildi. Yeni 1.600 istekte yaklaşık 265 ms beklemeyle anlık eşik %6,10, V0.8 %9,30, frekans %9,84 ve GRU %10,74 elde etti. Eski 1.686 istekte 290 ms beklemeyle V0.8 %8,50, GRU %8,51. Dağılımlar tam olarak eşitlenmedi. Bu analiz eşik seçimini değiştirmedi.

## Farklı platform

[H2OmniX, DMIAN test 01–05](https://huggingface.co/datasets/matkodu/dmian-dataset) eğitim ve model seçiminde kullanılmadı. Birim ve zaman doğrulamasından sonra [protokolü](dm-plan09.md) kaydettik. Beş seferde 173 kararın tamamı ayrıca O1-14 üzerinde hesaplandı. Ana puana eklenmedi. Girdide yalnızca IMU 1 var. Ölçümlerde paketleme nedeniyle zaman aralıkları değişiyor. Tek tek 100 Hz aralıklar yerine on örneklik blokların son zamanları denetlendi.

| Kaynak | Ortalama azalma | Gözlem |
|---|---:|---|
| IMU 1 | %12,01 | 14,02 → 12,34 °/s |
| IMU 2 | %11,72 | Aynı zamanlara en yakın blok |
| IMU 3 | %11,95 | Aynı zamanlara en yakın blok |
| Referans düşey eksen dönüş hızı | %11,53 | Zaman enterpolasyonu |
| Referans 100 ms net yönelim değişimi | %2,69 | Sonradan yapılan ek kontrol |
| Doppler yatay hız farkı | −%0,57 | 142 eşleşme, 31 dışarıda |

IMU 1'de 82 daha sakin, 44 daha hareketli, 47 eşit karar. Üçüncü seyirde %6,31 kötüleşme var. Beş seferin geri koymalı 3.125 sıralı tekrarında yaklaşık %95 aralık %2,89–19,96. Küme sayısı az. Diğer sensörler aynı araca ait, bağımsız tekne sayısını artırmaz. V0.8 burada −%0,73, basit eşik +%1,44 sağladı. Kararlar için ortalama GRU beklemesi 427 ms.

Referans açı kontrolü iki zaman arasındaki birim kuaterniyon farkından hesaplandı. 100 ms net açı ortalaması 1,244°'den 1,211°'ye düştü. Bu, düşük örnekleme hızı ve enterpolasyondan etkilenir. DVL farkı 0,15585'ten 0,15673 m/s'ye çıktı. Aktif Doppler ölçümü tetiklenmedi. Referans filtrelerindeki olası ortak veriler, zaman kayması ve eşleşmeyen çiftler hesaba katılmalıdır. Sensör doğruluğunda kazanım gösteremedik. [Açı verileri](angle09.json) · [İkinci tekne](external09.json)

## Görev bütçesi ve çekimserlik

1,5 °/s sınırında yeni CANOE grubunda 647 öneri, 23 aşım ve 595 kaçan uygun an var. H2OmniX’te 173 kararın hepsi temkinli. Yalnız dördü gerçekte bütçenin içindeydi. Bu durum sabit eşiğin başka platforma uymadığını gösteriyor. Eşiği sonuçlara göre gevşetmedik. [Paneldeki eşik deneyi](risk09.json) 100 ms’lik görev süresinde farklı açısal toleransların önerilere etkisini gösterir. Tolerans gerçek cihazın gereksiniminden belirlenmelidir.

[Altı profil](profiles09.json) yalnızca hareket üzerinde denendi. Standart hedefte 100 ms açısal yol %10,90 ve vektör toplamından yaklaşık net dönüş %11,28 azaldı. 500 ms su profili için hız azalması %1,76'ya düştü. Uzun görevlerde tek blok başlangıç payı yalnızca sezgisel bir tahmindir. Sonar, görüntü veya su kalitesi laboratuvarı deneyi yapılmadı.

## Donanım ve kayıtlar

Kartta iki ayrı çevrimdışı resmî koşu aynı %9,71816 sonucunu verdi. P95 hesap süreleri 31,20 ve 27,94 ms. Son çalışmada 18 birim testi de geçti. Bu süreler tek bir isteğin geçmiş kayıtlar üzerinde taranması içindir. Canlı sistemde fiziksel bekleme ayrıca gerçekleşir. Ölçümler eşzamanlı kararlılık testi ve bazı aşamalarda ek kıyaslardan etkilenmiş olabilir.

GRU ana CPU modelidir. Öğrenci ağı ayrı eğitildi. INT16'da öğrenci CPU’ya göre 33, INT8'de 634 zaman kararı değişti. 256 girdide ortalama mutlak çıktı farkı sırasıyla 0,00104 ve 0,02026. Öğrencinin tek ağ p95 süresi CPU’da 0,96 ms, INT16'da 1,44 ms ve INT8'de 1,52 ms. Üç evrişim ve iki ReLU kartta devredildi. INT8'in toplamda %10,26 hareket azalması sağlaması onu bağımsız doğrulama olmadan otomatik tercih yapmaz. Öğrenci CPU bile öğretmen GRU'dan 1.289 kararda farklıdır. [Derleme](distill09.json) · [Kıyas](hardware09.json)

Sabit O1-14'teki uzun testin ilk kodu [arşivde](frozen09/src/live09.py). Profil sayaçlarında tek blok ve 1,5 °/s sabitleri vardı. Yalnız standart profil bu şekilde test edildi. Diğer profillerin günlük özeti için görev süresine ve görev bütçesine göre hesaplama eklendi. Standart profilin kararları ve kalibrasyon kodu değişmedi. İlk kaynak özetini denetlerken yalnız src/live09.py için arşivdeki kopya kullanılır. [Canlı iz doğrulaması](live09.json).

O1-14 uzun koşusunda 1.799,993 saniyede 17.980 blok ve 360 tamamlanmış karar üretildi. Sıfırlama ve 100 ms üstü karar hesabı yoktu. Tek karar adımında hesap süresi p95 3,82 ms, en yüksek 5,08 ms. En uzun iki blok arası süre 103,17 ms. Bu son değer örnekler arası aralığı ölçer. Örneklenen tepe sıcaklık 38,98 °C, bellek 51,67 MiB, bir çekirdek eşdeğerinde ortalama süreç yükü %9,22. Kararlılık kaydı bazı kıyaslarla eşzamanlıydı. Kart sabit ve hareket zaten bütçe altındaydı. Bu yüzden 0 aşım değeri tekne üzerindeki yanlış öneri oranı olarak kullanılamaz.

## Demo nasıl okunmalı?

75,8 saniyelik uygulama kaydı tek çekimdir. 760 canlı blok, 15 canlı görev ve kayıtlı seyrin ilk 15 tamamlanmış isteği var. Soldaki akış O1-14'ün sabit IMU'su, sağ taraf CANOE 20-16-07 zaman kesitinin yeniden oynatımıdır. Sağdaki üç boyutlu tekne o kesitin jiroskop toplamına göre küçük bağıl hareketler gösterir. Grafik ve altyazı kayıt sırasında hesaplanıp çizilir. 15 örnekte ilk an 1,188 °/s, anlık eşik 0,768 °/s ve GRU 0,917 °/s. Kısa kesitte basit eşik daha başarılıdır. Genel karşılaştırmada tüm 3.286 istek kullanılır. Kayıt uygulama ekranını gösterir. Kartın kendisinin dışarıdan çekilmiş görüntüsü yoktur. Demo biçiminin kabulü organizasyonun kararına bağlıdır.
