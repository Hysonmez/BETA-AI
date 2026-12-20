# 100 Hz jiroskoptan tam hazırlık süresiyle erken öneri

**H2OmniX 01–05’te başlangıçtaki 173 isteğin birine zamanında doğru öneri geldi.** Aynı kayıtların başlangıcını 50 farklı noktaya kaydırınca üç farklı hedefe öneri verildi. İkisi doğruydu. Birinde üç IMU da 1,50 °/s sınırının aşıldığını gösterdi. Başlangıç seçimine duyarlılık ve düşük kapsama devam ediyor.

## 1. Ne öğrendik?

DMIAN-03’te istek 169. blokta geldi. Yazılım bir adım bekledi, 170. bloğun bitimiyle karar verdi ve 172. bloğu önerdi. Aradaki 171. bloğun on okumasından hiçbiri kararda kullanılmadı. Aynı hedef [önceki geç teyit deneyinde](../../v17/confirm/README.md) sekiz ek okuma sonrasında kabul edilmişti. İki deney aynı fiziksel olayı yakaladı.

| DMIAN-03 hedef 172 | Ölçüm |
|---|---:|
| V1.7 nokta tahmini ve üst tahmini | 1,429 ve 2,345 °/s |
| Yeni ağların ortalama merkez ve üst tahmini | 1,058 ve 1,457 °/s |
| Ağların tahmini olasılık ortalaması | 0,9223 |
| Hedefte IMU1, IMU2, IMU3 | 0,816 / 0,787 / 0,780 °/s |
| İlk hedefe göre ek bekleme | 109,872 ms |
| Son girdiden hedefin ilk örneğine kayıt süresi | 135,112 ms |
| Önceki geç teyitte aynı süre | 39,455 ms |

Buradaki zamanlar gerçek kayıtların zaman damgalarından geliyor. DMIAN kayıtlarında paketler kümelenebiliyor. Nominal 100 Hz, her ölçümün fiziksel olarak tam 10 ms arayla geldiği anlamına gelmiyor. Hesaplama, haberleşme ve cihazın fiziksel hazırlanması için kullanılabilecek net süre denizde doğrulanmadı.

## 2. Model ve ayrım

[İlk plan](plan.md), [ayar aşamasındaki ekleme](extension.md) ve [dosya özetleri](locked.sha256) tahmin üretiminden önceki adımları belgeliyor. [Çıkarım yordamı](../../../src/hf19.py) yalnızca geçmiş 80 üç eksenli jiroskop örneğini °/s olarak alır. ONNX Runtime üzerinde dört ağ çalışır. Ağlar rota, konum, saat, tekne kimliği, başka IMU veya sonraki örnekleri görmez. Ölçüm yapılacak zamanın seçimi ile o zamanda ölçüm önerisinin kabulü ayrı işlemlerdir.

- **Özellikler.** Beşer örneklik 16 parçadan hız ortalaması, parça içinde açısal ivmeye karşılık gelen hız farkı ve doğrusal eğim çevresindeki artık hareket çıkarılır. En son 12 parçaya 0,5, 1 ve 1,5 Hz için düzenlileştirilmiş sinüs ve kosinüs eğrileri uydurulur. Bu eğrilerin hedef merkezine uzatılması üç ek hız vektörü verir. Bunlar kayıtlı dalga periyodu ölçümleri olarak yorumlanamaz.
- **İlk iki ağ.** [1901](1901.json) ve [1902](1902.json) ayrı başlangıçlardan eğitim gördü. Her biri 39.791 parametre içeriyor. Hedef hızın merkezini, üst kantilini, uygunluk olasılığını ve dört yarım bloğun yardımcı hız vektörlerini tahmin ediyor.
- **İki ek ağ.** İlk iki ağın [ayar tablosunda](initial-calibration.json) hata koşullarını karşılayan olasılık eşiği yoktu. Bunun üzerine [1903](1903.json) ve [1904](1904.json) eklendi. Her biri 39.598 parametreli bu modeller hareket ölçeğine göre hız oranının logaritması için bir lojistik dağılım öğrenir. Tahmini üst kantiller ve olasılıklar dört ağ üzerinden ayrı ayrı ortalanır. Bu ortalama gelecekteki hareket için güvence sağlamaz.
- **Eğitim ve ayar.** DMIAN 06–09’un ilk %80’inde üç IMU’dan ayrı örnekler ile [V1.7 CANOE eğitim parçaları](../../v17/sources.json) kullanıldı. Bütün IMU’lar için aynı zaman sınırı IMU1’den alındı. DMIAN 10–11’in ilk yarısı ve CANOE geliştirme parçaları, kendi içlerinde ikiye bölündü. İlk bölüm eğitim turunu seçmekte, ikinci bölüm olasılık eşiğini ayarlamakta kullanıldı. DMIAN 06–09’un kalan %20’si yalnız IMU1 ile ayara katıldı. Her ağ 126.853 eğitim ve 10.703 doğrulama penceresi gördü. Pencereler örtüşüyor. Yatay eksen dönüşleri ve hız ölçeği değişimleri yalnız eğitimde uygulandı.
- **Kabul ölçütü.** [Son ayar tablosunda](calibration.json) merkez tahmini ≤ 1,50 °/s ve olasılık ≥ 0,98 birlikte uygulandığında 14.588 örtüşen istekte 6.356 öneri ve 44 hata görüldü. DMIAN 06–09 bölümünde yalnız 13 öneri vardı. Aynı ayar verisi iki model ailesinin geliştirilmesinde de kullanıldı. Sonuçlar bağımsız başarı ölçümü sayılamaz.

## 3. Tek başına ağların sonuçları

[Karar kayıtlarında](replay/metrics.json) her aday için dokuz karar adımının tahminleri hesaplandı. İlk uygun adımda seçim kesinleşti. Daha ileriki tahminlerin karara etkisi yok. İlk üç satır V1.7’nin 100 Hz kesitlerinde tekrar üretilebilir. Son satır iki ek ham CANOE kesitinin [sıfırıncı fazından](joint/phase.csv) gelir. Hücreler zamanında isabet / sınır aşımı sayılarını verir. Bu dört satırın sıfırıncı fazında geç öneri çıkmadı.

| Kayıt | Görev | Ayarlı 0,98 | Üst tahmin ≤ 1,50 ve olasılık ≥ 0,90 | Keşif 0,50 |
|---|---:|---:|---:|---:|
| H2OmniX 01–05 | 173 | 0 / 0 | 1 / 0 | 9 / 6 |
| H2OmniX 12–13 | 182 | 88 / 1 | 113 / 1 | 128 / 20 |
| CANOE dört kesit | 1.032 | 510 / 7 | 677 / 30 | 761 / 153 |
| CANOE ek iki kesit | 516 | 233 / 2 | 324 / 23 | 366 / 90 |

**0,98 koşulu tek başına ilk beş seyirdeki erken öneri sorununu çözmedi.** 0,90 ve üst tahmin denetimi daha çok istek yakaladı. Tek başına kullanıldığında CANOE’de hata sayısı arttı. 0,50 denemesi yüksek hata oranı nedeniyle yalnız tanı amaçlıdır. Ana V1.9 yöntemi üç sütundan ayrı değerlendirilir.

## 4. Zamanı sabit tutarak güven kararını sınama

[Birlikte kullanım planı](joint-plan.md) ilk sonuçlar görüldükten sonra yazıldı. Bu bölüm geriye dönük bir karşılaştırmadır. V1.8’in seçtiği anda V1.7 nokta tahminini yeniden hesapladık. Basit ortak koşul V1.7 nokta tahmini ve hızlı ağın üst tahmini ≤ 1,50 °/s iken hızlı ağ olasılığının ≥ 0,90 olmasıdır. Hareket koşullu sürüm buna V1.8’in zaten öneri vermesini veya isteğin başındaki 20 ortalama hız vektörünün RMS değerinin 1,50 °/s üzerinde olmasını ekler. [Özet](timing/summary.json) ve [seyir dökümü](timing/detail.csv) tüm satırlarda aynı hedefle hesaplandı. Hiçbir yöntem daha erken bir hedefe geçemedi.

| Sabit zaman | V1.8 | Basit ortak koşul | Hareket koşullu |
|---|---:|---:|---:|
| Ayar, 1.262 istek | 775 / 15 | 773 / 13 | 714 / 10 |
| Ana kıyas, 3.286 istek | 2.204 / 27 | 2.239 / 21 | 2.102 / 16 |
| CANOE 859 | 606 / 11 | 603 / 8 | 570 / 4 |
| H2OmniX 01–05 | 0 / 0 | 1 / 0 | 1 / 0 |
| H2OmniX 12–13 | 88 / 1 | 83 / 0 | 83 / 0 |
| CANOE 1.032 | 486 / 13 | 557 / 11 | 437 / 4 |
| CANOE 561 | 44 / 5 | 98 / 12 | 25 / 2 |

Ayar kümesinin 244 isteği Pohang 03, 26’sı DMIAN 10–11, 992’si CANOE doğrulamasından gelir. [V1.7 zamanıyla ek denetim](joint/counts.json) ayrı bir varsayım kullanır. Burada `joint` basit ortak koşul, `gated` hareket koşulu, `compound` ise V1.7 anına kadar 0,98 eşiğini sağlayan daha erken veya aynı andaki adaya öncelik veren yöntemdir. Bu son durumda uygun hızlı aday bulunamazsa hareket koşulu uygulanır. `bounded` ilk adaya ek olarak ≤ 1,50 üst tahminini şart koşar. `all_slots` alanları görev yerine tek tek karar anlarını sayar. [Faz ve grup sayıları](joint/groups.csv) ile [sıfırıncı fazın ve 01–05’teki tüm olumlu seçimlerin dökümü](joint/calls.csv) karşılaştırılabilir. Her seçeneğin ayrı ayrı kazanımları var. CANOE 561’deki 12 aşım, ana kıyastaki iyileşmenin farklı koşullara taşınacağının garanti edilemediğini gösteriyor.

## 5. Bütünleşik yöntemin 50 başlangıç kontrolü

[Güncel V1.9 uygulamasını](../../../src/team19.py) [sabitlenmiş dosyalarla](../locked.sha256) yerel CPU üzerinde tek istekli modda çalıştırdık. Model her karar için yalnızca o ana kadar bitmiş blokları gördü. Her seyirde ve her yeni fazda belleği temizledik. 0. fazda ilk 173 istekteki girdi, hedef ve kararlar aynı sürümün ayrı yerel çalışmasıyla eşleşti. Diğer fazlarda başlangıcı birer nominal 100 ms bloğuyla değiştirdik. [Toplu sonuç](integrated/summary.json) · [Fazlara göre tablo](integrated/phase.csv) · [Sayısal izler](integrated/numeric.npz)

Yüksek frekanslı ağ V1.8’in seçtiği anda çalışıyor. Hızlı ağın tahmini olasılığı en az 0,90 ve V1.7 nokta tahmini en çok 1,50 °/s olmalı. Bu iki koşula ek olarak iki yoldan en az biri gerekli.

- Hızlı ağın üst tahmini sınır içinde kalmalı. Son 24 istekte V1.8 üst tahminlerinin dörtte birinden azı uygun kaldığında, V1.8’in olumlu kararı veya 0,98 kuralı da gerekiyor. Bu geçmiş denetimi en az 12 tamamlanmış istek gerektiriyor.
- Diğer yol, hareket tahminlerini birleştiren modelin hata riskinin en fazla 0,20 ve belirsizlik eklenmiş üst tahmininin sınır içinde kalmasını gerektiriyor.

8.513 başlangıcın 1.075’inde on adaydan biri uygundu. İlk dokuz adayla 1.023 fırsat erişilebilirdi. 7 önerinin 5’i zamanında doğruydu, 2’si aynı yanlış hedefe denk geldi. Bu başlangıçların tamamında ilk 20 ortalama vektörün RMS değeri 1,50 °/s üzerindeydi. Yalnız 7 fazda öneri çıktı. Çoğu fırsat kaçtı. Her faz aynı beş fiziksel kaydın farklı başlangıçlarını içerir. 5.513 istekte ek geçmiş denetimi devreye girdi ve yalnızca bir doğru öneri çıktı. Her iki hatalı öneri ise geçmişte henüz 12 istek birikmeden geldi.

| Seyir ve hedef | Fazlar | IMU1 | IMU2 | IMU3 | 100 ms hesabı |
|---|---|---:|---:|---:|---:|
| 03 / 172 | 0, 1, 48, 49 | 0,816 | 0,787 | 0,780 | 0,816 |
| 03 / 349 | 27, 28 | **1,661** | **1,568** | **1,730** | **1,676** |
| 05 / 1468 | 47 | 0,764 | 0,680 | 0,643 | 0,804 |

Tablo °/s cinsindendir. İki yardımcı IMU ve aynı bitişteki 100 ms hesabı [önceki araştırmadan](../../v16/predictability/README.md) alındı ve yalnız kararlar tamamlandıktan sonra denetlendi. Yardımcı sensörler tam eşzamanlı değildir. Üçü de yanlış hedefte hareket eşiğinin aşıldığını gösterdi. [Önceki deneyde](preliminary/README.md) 04 / 803 de uygun bir hedef olarak yakalanmıştı. Geçmiş kuralı eklendiğinde bu öneri kayboldu. Yanlış hedef bu değişiklikten etkilenmedi. Tekne değişimi ve dalgalı seyirlerde doğru erken öneri sorunu açık kalıyor.

## 6. Kaynaklar ve tekrar üretim

DMIAN, CANOE ve Pohang veri sahipleri, lisansları ve birim kabulleri [kaynak bildiriminde](../../../NOTICE.md) açıklanıyor. CANOE için rad/s kabulü korunuyor. Girdi birimleri dönüşümden sonra °/s. Ham GPS, mutlak saat, görüntü ve ek sensör kimliği bu sonuç paketinde yer almıyor.

Takım dizininde NumPy ve ONNX Runtime ile mevcut kesitlerin ve karar kurallarının kontrolü yapılabilir. Geçersiz şekil, aralık, ileri bilgi sızıntısı, açısal ivme, eşik ve yeniden oynatma denetlenir. Sıfırda takılı sensörün tanısı ayrıca akış katmanında yapılmalıdır. Çıkarım süresi bu dizindeki yerel CPU için verilmiştir.

```sh
python3 -B -m unittest discover -s tests -p 'test_hf19.py'
python3 -B -m training.replay_hf19 run/hf19-replay
python3 -B -m training.phase_hf19 DMIAN run/hf19-faz
python3 -B -m training.joint_hf19 DMIAN TAKIP POHANG03_ZIP KESITLER run/hf19-ortak
python3 -B -m training.timing_hf19 DMIAN TAKIP POHANG03_ZIP run/hf19-zaman
```

Son üç komutta yerel kaynak önbelleği gerekir. `DMIAN` doğrulanmış `1-imu1.npy` türü dosyaları içerir. `TAKIP` V1.7'de ayrılan `later-20-16-07.raw` türü jiroskop kesitleri dizinidir. `POHANG03_ZIP` 03 seyrinin navigation.zip arşividir. `KESITLER` altı [CANOE parçasının](../../v16/fast/cuts.json) bulunduğu dizindir. Yeni çıktı dizini adları seçin.

Eğitimi yinelerken ayrı bir çalışma kopyası kullanın. Komutlar model ve ayarları yazar. PyTorch ve ONNX gereklidir. Donanım ve çalışma zamanı farkları sonuçları etkileyebilir.

```sh
python3 -B -m training.fit_hf19 DMIAN TAKIP
python3 -B -m training.scale_hf19 DMIAN TAKIP
python3 -B -m training.fit_hf19 DMIAN TAKIP --only-calibrate
```
