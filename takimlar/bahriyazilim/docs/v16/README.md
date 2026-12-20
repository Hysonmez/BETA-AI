# Bahrirota STABIL V1.6 · Deney raporu

**Kararımız, yarışma için V1.4’ü korumak.** V1.6, ana kıyaslamada 109 ek zamanında doğru öneri üretti. Yeni CANOE kesitlerinde 71 ek doğru öneriyle birlikte 6 ek sınır aşımı gördük. Ayrı bir yüzey teknesinde de V1.4 daha çok hareket azalttı. Başarı koşullarını sonuçlara göre değiştirmedik.

[İnteraktif inceleme](../../STABIL-V16.html) · [Ön plan](plan.md) · [Seçim kuralları](freeze.md) · [Karar](decision.json) · [Cihaz ölçümleri](board/metrics.json) · [Kayıt yöntemi](demo.md)

## Yeni karar yöntemi

Teknenin açısal hızını jiroskobun üç ekseninden hesaplıyoruz. Bir blok yaklaşık 100 ms sürüyor. İstek anında son 20 tamamlanmış blok var. Bir sonraki blok hazırlığa ayrılıyor. En erken ölçüm hedefi t+2. Bir kez karar verildikten sonra seçim değişmiyor. Beklenirse sonraki adımda yalnızca bitmiş yeni blok geçmişe giriyor.

V1.6, 12.623 parametreli, 40 gizli birimli bir GRU kullanıyor. Aynı geçmişten on hareket tahmini, on sıralama puanı, hareket eşiğine ilişkin bir olasılık, ilk hedefin üst tahmini ve dokuz kalan süre için bekleme değeri çıkarıyor. Eğitimde sonraki adımların gerçekleşmiş maliyetlerinden yararlanılabilir. Uygulama bu maliyetlere erişmez. [Ağın girdisi](../../src/input16.py) eksen dönüşlerine duyarsız hareket özetlerinden oluşur.

Sıralama ile bekleme avantajını birleştiren karar yöntemi geliştirme grubunda seçildi. Beklemek anlamlı bir kazanım vaat etmiyorsa mevcut hedef seçilir. En geç sekiz ek adım sonra seçim zorunludur. Öneri ayrıca denetlenir. İlk hedef için üst tahmin 1,50 °/s’yi aşarsa sistem seçtiği zamanı bildirip çekimser kalır. Güven payı ancak daha önce tamamlanan hedeflerin gerçekleşen hareketiyle güncellenir. Son 40 hata tutulur. En az 10 gözlemden sonra yerel hata dağılımı başlangıç kalibrasyonuyla birleştirilir.

**İki farklı kullanım** bulunuyor. Önceden karar gereken ölçümlerde yalnız zamanında gelen öneri kullanılabilir. Sürekli kayıtta hedef kapandıktan sonra [gözlem etiketini](observed/README.md) ayrıca eklemek mümkündür. Etiket ileriye dönük bir onaya çevrilemez. Hiçbir mod fiziksel bir araca komut göndermez.

## Hangi veriden ne öğrendik?

| Kayıt grubu | İstek | Hareket azalması V1.4 → V1.6 | Doğru ve zamanında | Sınır üstü | Geç |
|---|---:|---:|---:|---:|---:|
| Ana kıyaslama | 3.286 | %9,72 → %11,06 | 1.550 → 1.659 | 50 → 45 | 75 → 0 |
| CANOE, sonraki kesitler | 859 | %11,46 → %12,87 | 437 → 517 | 18 → 11 | 22 → 0 |
| H2OmniX, 01–05 | 173 | %12,01 → %9,08 | 0 → 0 | 0 → 0 | 0 → 0 |
| H2OmniX, 12–13 | 182 | %7,74 → %6,43 | 71 → 84 | 3 → 2 | 2 → 0 |
| MITO 31, yönelimden türetilen | 535 | %18,11 → %19,92 | 1 → 7 | 0 → 0 | 0 → 0 |
| Yeni CANOE, 4 kesit | 1.032 | %8,55 → %8,51 | 333 → 404 | 18 → 24 | 17 → 0 |
| 85 km, ayrı yüzey teknesi | 1.910 | %12,67 → %7,96 | 18 → 19 | 0 → 0 | 0 → 0 |

Hareket azalması, ilk hedefe kıyasla bütün seçimlerde RMS açısal hız toplamındaki oransal değişimdir. Değer büyüdükçe araç daha sakin anlarda örnekleniyor. Geç ve sınır üstü sütunları yalnız **önerileri** sayar. Doğru öneri, gözlenen RMS en çok 1,50 °/s ve ilk hedefe göre ek bekleme en çok 900 ms olduğunda sayılır. Başarı oranında çekimserliği gizlemiyoruz. Örneğin 01–05’te yanlış önerinin sıfır olmasının nedeni hiç öneri gelmemesidir. Bu tablo bir yarışma puan cetveli değildir.

### Eski yöntemle eşit koşullar

| 3.286 ana istek | Hareket azalması | Öneri | Sınır üstü | Zamanında doğru |
|---|---:|---:|---:|---:|
| Son değer | %0,00 | 1.090 | 55 | 1.035 |
| Doğrusal tahmin | %6,40 | 1.565 | 40 | 1.091 |
| Periyodik uyum | %7,57 | 1.645 | 57 | 1.409 |
| V1.4, en çok 9 ek adım | %9,72 | 1.675 | 50 | 1.550 |
| V1.4, en çok 8 ek adım | %9,31 | 1.658 | 51 | 1.607 |
| V1.6, yalnız hız tahmini | %9,93 | 1.633 | 52 | 1.581 |
| V1.6, yalnız sıralama | %10,61 | 1.676 | 45 | 1.631 |
| V1.6, yalnız bekleme değeri | %7,76 | 1.540 | 58 | 1.482 |
| V1.6, sabit hata payı | %11,06 | 1.913 | 59 | 1.854 |
| V1.6, seçilen ayar | %11,06 | 1.704 | 45 | 1.659 |

V1.4’ün de en fazla 8 adım beklediği kontrolde doğru öneri farkı 109’dan 52’ye iniyor. Sabit hata payıyla daha fazla uygun an yakalansa da hata sayısı 45’ten 59’a çıkıyor. Uyarlama, bu örnekte daha az hata karşılığında çok sayıda öneriden vazgeçiyor. Eğitim başlangıcına göre de değişkenlik var. Üç adayın ana test kazancı sırasıyla %8,82, %11,06 ve %7,57. Seçilen 1602 tohumunun geliştirme kaybı en düşüktü. Bu kıyaslar baştan belirlenmiş ana adayın koşullarını değiştirmez.

[Karşılaştırma tablosu](groups.csv) normal satırların yanı sıra iki ek kontrol içeriyor. `common` satırlarında geçmiş hareket ortak düşük hareket altkümesini belirler ve her seçim sayılır. Bu satırlardaki onaylar uygulamanın verdiği gerçek öneriler gibi yorumlanamaz. `quota` yalnız geliştirme grubundaki 195 öneriyi eşitler. Testte aynı sayıda öneri garantisi vermez.

### Fark tek bir seyre mi bağlı?

Ana fark +1,34 yüzde puan. Aynı kaynağın devamını bir arada tutan 5.000 eşli yeniden örneklemenin %95 aralığı +0,18 ile +2,92 puan. Aynı sekiz adım sınırında +1,75 puan, zamanında doğru farkının belirsizlik aralığı ise sıfırı içeriyor. Yalnız 10 kaynak seyir olduğundan başka teknelerde beklenebilecek kazanç kesinleşmedi.

Ana grupta tek bir seyri sırayla çıkarınca hareket farkı +0,85 ile +2,03 puan, doğru öneri farkı +74 ile +113 arasında kalıyor. Sınır üstü sayısında 5 adetlik avantaj bir seyir çıkarıldığında 1 adet dezavantaja dönüyor. Yeni kesitlerde 16 yeni hata ve 10 ortadan kalkan hata var. Tek başına 21-11-31 net yedi ek hata getiriyor. [Kaynaklara göre döküm](influence/README.md) · [Eşli aralıklar](paired.csv) · [Seyir tablosu](voyages.csv)

### Tekne, girdi sıklığı ve gerçek ölçüm

- **H2OmniX.** 20 fırsatlı görevde doğru an seçimi 4’ten 10’a çıktı. 10 seçimin 9’u diğer iki IMU ve alternatif zaman hesabı ile de örtüşüyor. On seçimin tamamında ham tahmin sınır üstünde. Hata payını sıfırlamak bu fırsatları onaya çevirmez. [50 başlangıç kaydırması ve üç IMU](predictability/README.md)
- **20 ms geçmiş.** Son iki CANOE kaydında aynı sayıda önerinin geriye dönük sıralamasında 71 yerine 55 sınır aşımı görüldü. Yalnız geçmiş veriden hedef oranı belirlediğimizde %50 hedefinde 57 ek doğru ve 9 daha az hata var. Gerçek öneri sayıları eşitlenmedi ve bir seyirde doğru sayısı azaldı. [Eşit sayılı inceleme](fast/README.md) · [Geçmişten ileri test](rate/README.md)
- **MITO.** CANOE’de gözlem sıklığını ve kayıt biçimini değiştirince sonuç değişiyor. Bu etki tek başına MITO’daki düşük öneri oranını açıklamadı. [Ölçüm zinciri deneyi](mito/README.md)
- **Doppler arşivi.** 629 tamamlanmış pencerede öğrenilmiş seçimin en düşük hız kuralına göre ortalama hata azalması %7,12. Aynı pencere içinde etiketlerin karıştırıldığı 20 çalışmanın en iyisi %1,37. Bu keşifsel arşiv sıralaması zamanında erken öneriden farklı bir görev. [Doppler incelemesi](doppler/README.md)
- **Zamanı seçtikten sonraki ilk Doppler paketi.** V1.6 ile iki seyir grubunda ortalama yatay hız hatası %2,05 ve %2,45 azaldı. İki belirsizlik aralığı da sıfırı içeriyor. Ayrıca paket her zaman seçilen bloğa yetişmedi. [Doğrudan ölçüm kontrolü](benefit/README.md)
- **Başka yüzey teknesi.** Aynı cihazdan gelmeyen 1.910 istekte hareket kazancı düştü. Kaynak 85 km’lik bir seyir. Süreler nominal 40 Hz bilgisine dayanıyor. [Atıf ve sınırlamalar](extra/extra16.md)

## O1-14 ve tekrar

[Referans yarışma sürümünün kaydı](board/pr15-durum.json) açık PR’daki `6a5c1d0b44906a61ee5413802379271b826a719b` sürümüne ait. Temiz kopyanın betikleri ve girdileri çalışma öncesi ve sonrasında karşılaştırıldı. [Aday ölçümü](board/v16-durum.json) ayrı bir yerel kopyada, aynı resmî ölçüm betiğinin takım klasörü seçeneğiyle yapıldı. Bu kopya yeni bir GitHub commit’i olarak sunulmuyor. İki ölçüm de aynı konumsuz test setinde yapıldı. V1.4 ölçümünde uzun IMU deneyi henüz başlamamıştı. V1.6 ölçümü sırasında bu deney de çalışıyordu. Tek bir çalıştırmadan hız üstünlüğü çıkarılamaz.

| CPU | Ortalama işlem | P95 işlem | Ortalama ek bekleme |
|---|---:|---:|---:|
| V1.4 | 12,08 ms | 31,26 ms | 277,80 ms |
| V1.6 | 15,16 ms | 38,26 ms | 254,54 ms |

İstek başına hesaplama, yeni veri beklenen zamanı hariç tutarak o istekteki adımların işlem süresini toplar. Gerçek cihazda yalnız blok sayısıyla 900 ms sınırı garanti edilemez. [Uygulama katmanı](guard/README.md) teslim anında süreyi denetler, geç öneriyi iptal eder ve ek istekleri yürüyen kararı durdurmadan reddeder. [Saatli tekrar](pace/README.md) ve [canlı kararlılık](health/README.md) ayrı raporlanır.

### TIDL

Üretimde kullanılan GRU, CPU üzerinde çalışıyor. Hızlandırıcı deneyi yardımcı evrişimli ağ üzerindedir. Sabit genişlikli giriş yerleşimiyle girişten bağımsız çıktı sorunu giderildi. 345 sabit girdide en büyük ham sapma 16,61’den yaklaşık 0,00950’ye düştü. Yalnız ilk anda sıra uyumunun yüksek olması tüm ardışık kararlar için yeterli değildir. [Katman ve dürtü testi](ti/README.md) · [Toplu arşiv deneyi](ti/arsiv/README.md) · [Ardışık denetim](ti/seri/README.md)

### Denetim adımları

Takım klasöründe Python, NumPy ve ONNX Runtime yeterli. Eğitim ya da uzak bağlantı olmadan çalıştırılabilir. O1’de paketle gelen ONNX Runtime kullanılmalı. Yerel CPU doğrulaması Python 3.12.14, NumPy 1.26.4 ve ONNX Runtime 1.21.0, kart ölçümü Python 3.10.12, NumPy 1.26.4 ve TI ONNX Runtime 1.15.0 ile yapıldı.

```sh
python3 -B -m training.check16
python3 -B -m training.check16 --full
python3 -B -m unittest discover -s tests
python3 -B -m training.panel16
```

İlk komut veri, karar ve model özetlerini doğrular. Tam denetim geliştirme ayarlarının seçiminden başlayarak tekli çıkarımı, 15.954 kart kararını ve çoklu karşılaştırmaları yeniden üretir. [ONNX](../../model/v16/stop-1602.onnx) 55.080 bayt. Yerel ve kart seçimleri aynı. Tahmin ve üst tahminlerin en büyük mutlak farkı yaklaşık 0,0000483 °/s.

Adayı yarışmanın betiğiyle sınamak için takım klasörünü ayrı bir geçici dizindeki `takimlar/bahriyazilim` konumuna kopyalayın. Yalnız o kopyada `degerlendir-v16.sh` dosyasını `degerlendir.sh` adıyla kullanın. Yarışma deposundaki `olcum/calistir.py` dosyası değiştirilmez. Ana kopyada `bash degerlendir.sh` V1.4, `bash degerlendir-v16.sh` V1.6 sonucunu üretir.

### Eğitimin ayrılması

Ağırlık üretiminde Pohang 00–02 ve DMIAN 06–09’dan 91.175 pencere, geliştirmede 03 ile 10–11’den 13.560 pencere kullanıldı. Model seçimi geliştirme hatasıyla yapılır. Çalışma noktası ve üst tahmin kalibrasyonu için ayrı istek özetleri ayrıldı. Bunlar aynı geliştirme seyirlerinden geldiği için kalibrasyonun tamamen bağımsız bir tekne örneği olduğu öne sürülemez. Üç başlangıç 24’er tur eğitildi. Seçilen ağın ağırlıkları 12. turdan geldi.

Eğitim için [V1.5’teki](../v15/README.md) ham veri hazırlığı ve [geliştirme bağımlılıkları](../../training/requirements.txt) gerekir. `training.fit16` ve `training.choose16` çıktıları üzerine yazar. Bu nedenle yalnız ayrı bir çalışma kopyasında `python3 -B -m training.fit16 --device cpu` ve ardından `python3 -B -m training.choose16` çalıştırılabilir. Eğitim MPS üzerinde yapıldı. Farklı cihaz ve sürümlerde aynı ağırlıklar garanti edilmez. Tekrarlanabilirlik denetimi paketlenmiş ONNX modeli üzerinden yapılır.

[Ön kayıt](locked.sha256) · [Deney girdileri](trial.sha256) · [Yeni kesitlerin bütünlüğü](holdout.sha256) · [Tüm atıflar](../../NOTICE.md)

## Cihazda eşzamanlı çalışma

Dört kayıtlı seyir aynı kuyruğa kendi örnekleme aralıklarıyla verildi. 2.153 saniyelik çalışmada 51.524 blok ve 1.032 istek işlendi. 1.031 seçim dondurulmuş kararla aynıydı. Bir çekimser seçim, 20 ms’lik uygulama teslim bütçesi aşıldığı için iptal edildi. 428 önerinin 404’ü hem uygun hem zamanındaydı. Bu ölçümde hareket sensörü ve kayıtlı seyirler aynı kartta birlikte çalıştı. [Kuyruk denetimi ve iptal edilen örnek](pace/README.md).

TIDL16 için seçim öncesi CPU denetimi, yardımcı ağda 6.401 isteğin zamanını ve onay sonucunu iki çalıştırma sırasında da CPU ile eşleştirdi. Her istekte en az bir CPU hesabı gerekti. Yük altındaki ana kıyaslamada süre %31,6–33,3 uzadı. Bu nedenle gerçek zamanlı yolu hızlandırmak için bu yönteme geçmedik. [Dört gruptaki kararlar ve süreler](ti/seri/README.md)

### Arşivdeki hız farkı

Uzun IMU deneyi bittikten sonra ölçümleri iki sırada, aynı O1-14 üzerinde tekrarladık. 96’lı gruplar ve yalnız eşitlik halinde CPU denetimiyle 3.286 girdinin 35’inde yeniden hesaplama gerekti. İlk adımda en düşük puanın konumu 3.286 girdinin hepsinde özgün CPU ile eşleşti. Altı süre ölçümünün ortancasında 922,76 ms yerine 161,31 ms, yani 5,72 kat hız farkı elde edildi. Yakın puanlarda daha sık CPU’ya dönen seçenek 206,08 ms sürdü. Bu sonuçlar önceden hazırlanmış girdilerin yardımcı CNN ile toplu puanlanması içindir. [Ayrıntılı arşiv karşılaştırması](ti/arsiv/README.md).
