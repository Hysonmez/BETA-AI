# STABIL V2.1 · Yeni tekne ve karşılaştırma deneyleri

[Kararları karşılaştır](../../STABIL-KARSILASTIRMA.html) · [3B ekran](../../demo-final/STABIL-FINAL.html) · [Ölçüm kalitesi](quality/README.md) · [TIDL derleme deneyi](ti/README.md)

**Beach Pond’daki 601 istekte temkinli V2.1, 384 doğru ve 8 hatalı erken öneri verdi.** Basit eşik 499 doğru ve 30 hatalı öneri verdi. V2.1’in bu profili 22 hatayı önleme karşılığında 115 doğru öneriden vazgeçti. Bu net farktır. Çevrimiçi öğrenme normal profilde 12 ek doğru öneri getirdi. Önceden seçtiğimiz temkinli profilde toplamlar değişmedi.

**Donanım kapsamı** · O1-15 son randevuda hazır duruma geçmedi. Bu bölümdeki V2.1 testleri yerelde yapıldı. [TIDL8 ve TIDL16](ti/README.md) sonuçları x86-64 emülasyonuna aittir. Kartta doğrulanan [yarışma ölçümü](../v14/board/durum.json) ve [canlı IMU demosu](../../README.md#demo-videosu) önceki sürümlerin kayıtlarıdır.

## Ne sabit kaldı?

V2.1 arşivindeki model, kaynak kodu, eski eğitim ve sınama yordamları ile eski girişleri [özet listesine](sabit.sha256) bağladık. Ağırlıklar, çalışma eşikleri, hareket ve zaman sınırları aynı. [Plan](protokol.md) ile [değerlendirme kodu](deney.sha256) yeni teknenin kararlarını hesaplamadan önce yerelde sabitlendi. Dışarıdan bir kayıt kuruluşu zaman doğrulaması yapmadı.

Yeni tekneye ait sonuçları kullanarak profil değiştirmedik. Burada bağımsızlık, arşivdeki eski eğitim ve geliştirme kayıtlarına göre yeni bir araç ve seyrin kullanılması anlamındadır. Deney ekibimiz tarafından yapıldı. Her bölümün başlangıcında tekne belleği boş. Yeni seyir sırasında yalnızca tamamen kapanmış hedeflerden öğreniliyor.

## 1 · İlk kez kullanılan su üstü aracı

Krasnosky, Roman ve Casagrande’nin [Pontoon of Science veri kümesi](https://seaward.science/data/pos/) içinden Beach Pond’un [ilk 706 MiB bölümünü](quality/pond/source.json) işledik. Tek bir tatlı su seyrinde 3.004,747 saniye boyunca 300.479 ölçüm geldi. IMU paketlerinin sıra numaralarında atlama yok. Kaynak zaman damgaları arasında 9–10 ms var. Sonar saatinde ayrıca bir kesinti görüldü. Bu kesinti IMU sonuçlarını etkilemedi.

Sekiz hatayı 601 isteğin tamamına bölerek bir doğruluk oranı üretmiyoruz. Temkinli profilin **392 önerisinin 384’ü isabetli** (%97,96). En az bir geçerli hedef olan 534 isteğin **384’ünü yakaladı** (%71,91). Diğer 67 istekte geçerli hedef yoktu. Hatalı önerinin maliyetiyle kaçan fırsatın maliyeti farklı olduğundan iki sayıyı birlikte gösteriyoruz.

| Yöntem | Doğru | Hatalı | Çekimser | Kaçan fırsat | Ek bekleme |
|---|---:|---:|---:|---:|---:|
| Son 100 ms için eşik | 499 | 30 | 72 | 35 | 28 ms |
| Beş blok ortalaması | 485 | 30 | 86 | 49 | 17 ms |
| Kalman | 497 | 32 | 72 | 37 | 33 ms |
| Tek geçiş ağı | 493 | 31 | 77 | 41 | 21 ms |
| V2.0 | 383 | 7 | 211 | 151 | 345 ms |
| Temkinli sabit | 384 | 8 | 209 | 150 | 347 ms |
| **V2.1 temkinli** | **384** | **8** | **209** | **150** | **347 ms** |
| Normal sabit | 406 | 8 | 187 | 128 | 352 ms |
| V2.1 normal | 418 | 8 | 175 | 116 | 357 ms |

Ek bekleme öneri verilen isteklerde ilk fırsata göre ortalamadır. İki yöntem her zaman aynı istekte öneri vermez. İşlemci gecikmesi ayrıca ölçülür. 900 ms sınırı ilk hedefe göre belirlenir. Tekneye komut gönderilmedi.

[İstekler](pos/requests.csv) · [Tüm sonuçlar](pos/comparison.csv) · [Eşli farklar](pos/paired.csv) · [Zaman denetimi](pos/meta.json)

## 2 · Yapay zekânın katkısı ne kadar?

Aynı fiziksel hedefe giden kararları, ham hız tahminlerini ve kalibrasyonu ayrı sınadık. Basit yöntemler yalnızca başvuru anına kadar görülmüş jiroskop hızlarını kullanır. Geçiş ağı ayrıca ivmeye bakabilir. Bütün yöntemlerde iki saniyelik geçmiş, geleceğe bakan aynı 100 ms hazırlık aralığı ve aynı dokuz hedef var. Altı eksenle çalışan tam sistemin yararını tek başına sinir ağına bağlamak mümkün değil.

- **Nokta tahmini.** Yeni seyrin 5.409 adayında hareketli ortalama 0,215, son blok 0,231, tek geçiş ağı 0,242 ve Kalman 0,243 °/s ortalama mutlak hata verdi. Bu ölçüte göre en iyi yöntem hareketli ortalama. Ortak 0,20 °/s ek payla geçiş ağı 491 doğru ve 22 hatalı, hareketli ortalama 472 doğru ve 25 hatalı öneri verdi.
- **Çevrimiçi kalibrasyon.** Normal profilde 406 doğrudan 418’e geçildi, hatalar 8’de kaldı. Tüm istekler üzerinden fark +2,00 yüzde puan. Yaklaşık bir dakikalık 51 blokla yapılan eşli yeniden örneklemenin ortadaki %95 aralığı +1,14 ile +3,00 puan. Bu aralık tek seyir içindeki değişkenliği gösterir. Temkinli profilde aynı karşılaştırma 384 / 8 ve 384 / 8 verdi.
- **Sert hareket.** İlk iki saniyede ortanca açısal hareket 3 °/s veya üstünde olan 41 isteğin yalnızca altısında uygun fırsat vardı. Temkinli ve normal profiller ikisini yakaladı, hata yapmadı. Bu veriyle ağır deniz koşullarına genelleme yapamayız.

### Aynı hata sayısında sonuç değişiyor mu?

Ayrı bir incelemede, sonuçları gördükten sonra her karşılaştırma yönteminin izin sınırını 0,00–1,50 °/s aralığında 0,01 adımlarla taradık. 151 denemede gerçekleşen hatalı öneri sayısı temkinli V2.1’i aşmayan noktalar arasından en çok doğruyu alanı gösteriyoruz. Bu tanısal tarama rakiplere aynı kayıt üzerinde ayar yapma avantajı verir. Geriye dönük seçilen hiçbir eşiği ürüne eklemedik.

| Kayıt | Hata üst sınırı | Son blok | Ortalama | Kalman | Tek ağ | Temkinli V2.1 |
|---|---:|---:|---:|---:|---:|---:|
| [Beach Pond](pos/curve/bounds.csv) | 8 | 376 | 404 | 365 | 449 | 384 |
| [Geliştirme kayıtları](known/curve/bounds.csv) | 10 | 321 | 229 | — | 358 | 772 |
| [GX-MTI](gxmti/curve/bounds.csv) | 10 | 483 | 443 | — | 455 | 437 |

Boş hücrede taranan hiçbir eşik hata koşulunu karşılamadı. Kalman tahminleri negatifse sıfırla sınırlandıkları için sıfır eşiğinde de öneri verilebilir. Bu tarama, sistemin her koşulda daha iyi olduğu sonucunu desteklemiyor.

## 3 · Önceden bilinen kayıtlar ve ek sınama

[H2OmniX, CANOE ve DIMDA](known/comparison.csv) içindeki 2.655 istekte V2.0’ın 755 / 10 sonucuna karşı temkinli V2.1 772 / 10, normal V2.1 873 / 17 verdi. [Aynı kararlar](known/requests.csv) arşivdeki önceki çalıştırmayla karşılaştırıldı. H2OmniX 01–05’te 173 isteğin 19’unda fırsat var. Temkinli V2.1 yine 5 doğru ve 1 hatalı öneri verdi.

[GX-MTI kaydında](../../data/sea_final/KAYNAK.md) nominal 58 dakika 13 saniye boyunca [698 istek](gxmti/comparison.csv) sınandı. V2.0 411 / 10, temkinli V2.1 437 / 10, normal V2.1 479 / 18 verdi. Aracın kimliği, üçüncü jiroskop ekseninin birimi ve gerçek donanım saati belirsiz. Bu nedenle bu sonuçları ayrı tutuyoruz.

## 4 · Gerçek ölçümler

[Ölçüm kalitesi raporu](quality/README.md) hem ilk fırsat hem sabit dört blok bekleme karşılaştırmasını içeriyor. H2OmniX’te 89 Doppler eşleşmesinde ilk fırsata göre yatay hız farkı %13,72 azaldı. Sabit beklemeye göre fark %9,71 arttı. Yeni seyirde 99 öneriyi sonar saati nedeniyle dışarıda bıraktık. Geri kalan 293 çiftte sonarın yerel geometrik sapması ilk fırsata göre %1,17 arttı. Sabit beklemeye göre %14,40 azaldı. Her iki sonar aralığı sıfırı kapsıyor. Mutlak derinlik doğruluğunu veya genel ölçüm kalitesi artışını doğrulayamadık.

## 5 · Tekrarlama

Takım klasöründen çalıştırın. NumPy ve ONNX Runtime gereklidir. Çıktı dizinleri yeni olmalıdır. Yeniden dağıtım izni doğrulanamadığı için Beach Pond ham verisi arşivde bulunmuyor. [Kaynak indirme ve hazırlama](quality/README.md) bölümündeki adımla beach_pond.tar.gz dosyasını edinin. Kaynak bölümün SHA-256 özetini doğrulayın.

```sh
shasum -a 256 -c docs/final21/sabit.sha256
shasum -a 256 -c docs/final21/deney.sha256
python3 -B -m unittest discover -s tests
python3 -B -m training.final21 run/known
python3 -B -m training.quality_final_pond beach_pond.tar.gz run/beach.npz --mib 706
python3 -B -m training.final21 run/pos --external run/beach.npz
python3 -B -m training.final21 run/gxmti --external data/sea_final/gxmti.npz
python3 -B -m training.curve_final21 run/curves run/pos --external run/beach.npz
python3 -B -m training.report_final21
python3 -B demo-final/verify.py
```

Yerel plan ve kod özetleri sonuçların hangi sürüme ait olduğunu denetler. Karar ekranı paketteki CSV kayıtlarını okuyan oluşturucuyla yeniden üretilebilir. O1 ölçümüne ait olabilmesi için sonuçların kart üzerinde ayrıca çalıştırılıp kaydedilmesi gerekir.

## 6 · Zamanlama

[Mac’te 30 dakikalık deneme](mac30/summary.json) temkinli profilde ilk beş H2OmniX kaydını kaynak zamanında tekrarladı. Bu bir yük ve zamanlama sınamasıdır. Tekrarlanan kayıtlar bağımsız seyir sayılmadı. 18.001 blok, 365 istek, 364 tamamlanan karar ve hedef, 13 iletilen öneri vardı. Süre dolduğunda son istek açıktı. 0 iptal ve 0 akış sıfırlaması gözlendi. Son blok zaman damgasından karara kadar 95. yüzdelik 13,45 ms, en yüksek 15,19 ms oldu. İstekle karar arasındaki 95. yüzdelik, sakin anı bekleme dahil 830,30 ms. En yüksek süreç belleği 76,67 MiB. Mac’te sistem sıcaklığı ölçülmedi.

[Olay dökümü](mac30/events.csv) · [Kaynak tüketimi](mac30/resources.jsonl) · [Yalnız fiziksel IMU ile çalışan ekran](../../demo-final/live/README.md)

```sh
python3 -B -m training.soak_final21 run/soak --seconds 1800
python3 -B -m training.board_final21 run/board
python3 -B -m training.board_final21 run/board --check
```
