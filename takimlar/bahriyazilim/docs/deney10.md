# STABIL 1.0 · Güven kararı deneyi

## Önce hareket, sonra öneri

İstek geldiğinde son 20 jiroskop bloğuyla on adet 100 ms süren ölçüm penceresi için hız tahmini yapılır. Zaman t ise t+1 hazırlık için ayrılır. İlk ölçüm t+2, son ölçüm t+11 bloğudur. Bekledikçe tahmin yenilenir. En yakın aday kalanlardan daha yüksek tahmin almıyorsa onu seçeriz. Dokuz ek blok dolduğunda seçenek kalmaz. Seçilen an 1,5 °/s örnek sınırını aşabilecekse model temkinli kalır. Hiçbir fiziksel tetikleme yapılmaz.

V0.9 ve V1.0 birebir aynı zamanı seçer. İkisi arasındaki fark, seçilen anın kullanılmasını öneren ikinci aşamadadır. Model arızası, ölçüm tahmininin sınırı aşması, güven payının fazla gelmesi ve ileride daha iyi bir fırsat görülmesi farklı nedenlerle gösterilir. IMU verisi bozulursa geçmiş silinir.

## Tekne hareketine göre kalibrasyon

Eski karar kuralı son 40 görevdeki işaretli tahmin hatalarını aynı birimde saklıyordu. Yeni sürümde her istek için son 20 üç eksenli ortalama hız vektörü g kullanılır. Hareket ölçeği D = 0,1 + √ortalama(‖gᵢ − gᵢ₋₁‖²). Her görev tamamlandığında (gerçekleşen hız − tahmin) / D saklanır. Tahmin anındaki D kullanılır. Başlangıç payı 1,45351 × (0,04 + 0,16 × tahmin). On tamamlanmış sonuçtan itibaren geçmiş oranların küçükten büyüğe sıralı dizisinde yukarı yuvarlanan 0,90 × (n+1) sırasındaki değer güncel D ile çarpılır. İki payın büyüğü alınır.

Anlık koşullara göre pay büyüyebilir veya başlangıç seviyesine dönebilir. Kalibrasyon sensörün toleransını değiştirmez. Zaman bağımlılığı ve tekne değişimi nedeniyle %90 kapsama garantisi yoktur. Bu uyarlama yalnız standart profildedir. Daha uzun profiller önceki deneysel yaklaşımı kullanır.

## Hangi kayıtlar ne için kullanıldı?

- Eğitim Pohang 00–02, model ve seçim kuralı 03 ilk yarı, başlangıç kalibrasyonu 03 ikinci yarı. GRU 18 turda AdamW, 0,004 başlangıç öğrenme oranı, 768 pencere ve sabit 31409 tohumu ile eğitildi. V0.9’da seçilen ağırlıklar değişmedi.
- İlk 1.686 istek V1.0 güven kuralının geliştirilmesinde kullanıldı. Ön denemelerde farklı güven sıraları ve pay tabanları incelendi. Ardından sekiz hareket ölçeği arasında eski hata sayısını aşmadan uygun öneri sayısını en çok artıran aday seçildi. [Kıyas kodu](../training/scales10.py)
- Sonraki 1.600 CANOE isteği ve H2OmniX sonuçları V0.9’da incelendi. Bu verilerdeki V1.0 sonuçları geriye dönük karşılaştırmadır.
- [Yeni deney planı](plan10.md) ve [dosya özetleri](plan10.sha256) yeni zaman aralıkları alınmadan hazırlandı. Harici zaman damgası yoktur. Dört CANOE seyrinde önceki kayıtların 142 saniyeden fazla ilerisinden 481 yeni istek alındı. Aynı teknedeki farklı zamanlar. [Kesit bilgileri](sources10.json)
- H2OmniX beş seferden 173 görev içeren farklı bir platform. İkinci ve üçüncü IMU aynı platformdadır. Konum ve mutlak zaman paylaşılmaz. [Kaynaklar ve birim varsayımları](../NOTICE.md)

İlk 1.686 istekte [sekiz ölçeği](scales10.json) karşılaştırdık. Eski yöntemin 27 hatasını aşmayanlar arasında en çok doğru öneriyi hareket farkı ölçeği verdi. Seçim tablosunu `python3 -B -m training.scales10` ile yeniden üretin. Bu kısım seçimde kullanıldığı için bağımsız test sayılmaz.

## İki soruyu ayrı puanlama

Ana metrik, tüm isteklerde 100 × (1 − seçilen hız ortalaması / ilk fırsat hızı ortalaması). Zamanlama sırasında daha az gövde dönüşü hedeflenir. Büyüklük üç eksenli jiroskobun 100 ms boyunca vektör normunun kareli ortalamasının kareköküdür. Bu metrik bir ölçüm cihazının doğruluk yüzdesini vermez. Her istek hesaba katılır. Yüksek hareketli istekler toplamı daha çok etkileyebilir.

| Kesit | V0.9 doğru / hatalı öneri | V1.0 doğru / hatalı öneri | Uygun olduğu halde önerilmeyen, önce → sonra |
|---|---:|---:|---:|
| Önceki 1.686 | 866 / 27 | 931 / 27 | 463 → 398 |
| Sonraki 1.600 | 624 / 23 | 694 / 23 | 595 → 525 |
| Ana test 3.286 | 1.490 / 50 | 1.625 / 50 | 1.058 → 923 |
| Yeni 481 | 100 / 5 | 120 / 6 | 184 → 164 |

Ana sette 242 yeni öneri ve geri çekilen 107 öneri var. Yeni önerilerden 12’si hatalı, geri çekilenlerin de 12’si hatalı. Genel hata sayısının aynı kalması her görevin risksiz olduğu anlamına gelmez. Ana sette gerçekleşen hızın üst tahminden küçük veya eşit olduğu pay %91,75’ten %91,33’e geriledi. [Eşleşen kararlar](card10/pair.json)

| Yeni CANOE kesiti | İstek | Önce hatalı / öneri | Sonra hatalı / öneri |
|---|---:|---:|---:|
| 20-16-07 | 121 | 1 / 2 | 1 / 8 |
| 21-11-31 | 121 | 2 / 4 | 3 / 7 |
| 20-18-07 | 120 | 2 / 6 | 2 / 18 |
| 21-14-08 | 119 | 0 / 93 | 0 / 93 |

Toplamda 21 yeni önerinin 20’si doğru. İki sürümde de öneri başına aşım %4,76. V1.0'da ilk üç seyirde toplam 33 önerinin altısı sınırı aşıyor. Son seyrin etkisi büyük. Seyir bazında %5 güvence sağlandığı ileri sürülemez. 481 isteğin 203'ünde hareket azaldı, 123'ünde arttı, 155'inde değişmedi. Ortalama azalma %6,70. [Kart sonuçları](card10/fresh10.json)

## Yapay zekânın katkısı

Aynı dört CANOE seyrinde her yönteme aynı on ölçüm seçeneği verildi. Tabloda her hücre sırasıyla ilk fırsata göre **ortalama hareket azalması**, **ortalama ek bekleme** ve **1,5 °/s sınırı içindeki seçim sayısı** gösterir. Tüm seçimler sayıldı. Güven kararı bu karşılaştırmada uygulanmadı. Yöntemlerin bekleme üst sınırı ortak, ortalama bekleme süreleri farklı.

| Zaman seçimi | Sonraki 1.600 | Yeni 481 |
|---|---:|---:|
| İlk fırsat | %0 · 0 ms · 1.075 | %0 · 0 ms · 254 |
| Anlık hız eşiği | %6,15 · 416 ms · 1.198 | %2,67 · 408 ms · 277 |
| Frekans uyumu | %9,32 · 233 ms · 1.228 | %4,99 · 247 ms · 275 |
| Doğrusal | %6,68 · 385 ms · 1.202 | %4,20 · 397 ms · 299 |
| V0.8 | %10,10 · 344 ms · 1.232 | %6,43 · 349 ms · 283 |
| TCN | %6,11 · 287 ms · 1.193 | %2,38 · 296 ms · 280 |
| GRU | %10,74 · 265 ms · 1.219 | %6,70 · 282 ms · 284 |

Yeni 481 istekte GRU 284 uygun zaman seçti, bunların 120’si için olumlu öneri verdi. Doğrusal yöntem 299 uygun zaman seçti. GRU ortalama hareket azalmasında en iyi gözlenen değeri verdi. Ancak frekans yöntemine göre bağıl kazanımın yaklaşık %95 aralığı −%3,48 ile +%6,30 arasında. Anlık eşiğe göre aynı aralık +%1,09 ile +%7,11 arasında. Her yönteme üstünlük sonucuna varamayız.

Bu ek karşılaştırma sonuçları gördükten sonra yerel CPU’da yapıldı. Her seyrin içinde on ardışık istekten oluşan dairesel bloklar 5.000 kez örneklendi. Her tekrar aynı istekleri tüm yöntemlerde eşleştirir ve seyir ağırlıklarını sabit tutar. Aralıklar bu seyirlerdeki değişkenliği özetler, yeni tekne belirsizliğini kapsamaz. Çoklu karşılaştırma düzeltmesi yapılmadı. [Ham sayılar](baselines10.json) · [Yeniden üretim](../training/baselines10.py)

## Dış platform ve ölçüm kalitesi

H2OmniX’te 173 görevde ortalama açısal hız %12,01 azaldı. Sabit 1,5 °/s sınırıyla 21 istekte en az bir uygun an mümkündü. Seçilen anların dördü uygundu. Her iki sürüm de tüm görevlerde temkinli kaldı. Bu platformda kullanıma hazır bir öneri sistemi gösteremedik.

Doppler hız farkını önce [önceden belirlenen eşlemeyle](dm-plan09.md) ölçtük. İlk an ile GRU arasında ortak 142 görevde fark ortalaması 0,15585’ten 0,15673 m/s’ye çıktı, %0,57 kötüleşti. 31 eksik eşleşme var. [Karttaki 173 kayıt](card10/external10.json)

Ayrı, keşifsel analizde dört yöntemin tamamının eşleştiği 132 isteğe baktık. İlk an 0,14924, anlık kural 0,15830, V0.8 0,15260, GRU 0,14720 m/s. GRU ile %1,37 iyileşme görülüyor fakat 5 seyri bütün halinde 5.000 kez yeniden örnekleyince yaklaşık %95 aralık −%6,72 ile +%11,79. GRU için 38 istekte aynı Doppler örneği eşleşti. Sonuç örneklem seçimine duyarlı. Sensör doğruluğu kazanımı kanıtlanmadı. [Karşılaştırmalı analiz](quality10.json)

## Hata durumları ve süreler

[100 yapay senaryo](faults10.json) sabit gürültülü sinyalde 20'şer zaman kesintisi, aralık aşımı, sayısal bozulma, donma ve yinelenen zaman damgası içerir. Hepsinde sıfırlama görüldü. Yeni sinyal sabitken yeniden kalibrasyon ve geçmiş toplama sonrasında ilk karar 4,00–4,01 sn içinde geldi. Gerçek SPI bağlantı hatası uygulamayı sonlandırabilir. Hareket halindeki araçta otomatik yeniden başlama garanti edilmez.

Dokuz blok 900 ms nominal ek bekleme yapar. Ana kayıtlarda 240 istek 900 ms’yi, 11 istek 910 ms’yi aştı. En uzun süre 943,29 ms. Ölçüm hazırlığı ayrıca bir blok. Kesin zaman kısıtı olan saha görevinde fiziksel saatle ek koruma gerekir.

## O1-05 üzerinde doğrulama

Resmî çevrimdışı betiğin üç koşusunda 3.286 isteğin zaman seçimi ve önerisi eşleşti. [Son koşuda](card10/isolated/ozet.json) betik 44,45 saniyede çalıştı. Bir isteğin p95 hesap süresi 31,01 ms. Tek isteğin gerekirse art arda yaptığı tüm tahminler bu sürededir. Geçmiş kayıttaki fiziksel bekleme bu süreye eklenmedi.

[Beş dakikalık canlı oturum](card10/live.json) sırasında 2.980 blok, 60 karar ve 60 sonuç kaydedildi. Sıfırlama ve 100 ms'yi aşan hesap görülmedi. Canlı bir karar adımının p95 süresi 4,11 ms, en uzunu 8,51 ms. İşlemin ortalama CPU tüketimi tek çekirdeğin %9,40’ı, örneklenen en yüksek RSS 51,13 MiB ve en sıcak bölge 43,61 °C. [Günlük](card10/live.jsonl) ve [ayrı 20 saniyelik profil](card10/isolated/profile.jsonl) sabit karttan alındı. [Kartın yapay arıza sonuçları](card10/isolated/faults10.json) yerel sonuçlarla aynı. Arıza denemeleri yazılım girdisine uygulandı.

## Yeniden üretim

Temel uygulama için README yeterli. Eğitim araştırması için ayrı kopyada ve ayrı Python ortamında training/requirements.txt kullanın. data/gyro0–3 yalnız göreli zaman, geçerlilik, gyro ve hız özetlerini içerir. Sırasıyla training.fit09 ve training.select09 modülleri model ve seçim dosyalarını yeniden yazar. İsteğe bağlı training.distill09 ile öğrenci eğitilebilir. training/tidl09.sh, TI araçlarını içeren ve ayrıca sağlanması gereken yerel bahrirota-tidl:11.0 Docker imajını bekler. Aday pakette TI derlenmiş ikilileri bulunmaz. Ana görev için bu adımlar gerekmiyor.
