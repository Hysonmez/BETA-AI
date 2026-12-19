# MORVE ThermoSense

**T3 Gemstone O1’in en sıcak işlemci bölgesi 30 saniye sonra kaç derece olacak?** ThermoSense, kartın üç termal bölgesini saniyede bir okur. O1’in işlemcisinde yaptığı her tahmini, 30 saniye sonra gelen ölçümle eşleştirir. Operatör o anki sıcaklığı, öngörüyü ve gerçekleşen hatayı aynı ekranda izler.

[50 saniyelik kesintisiz O1 gösterimini izle](https://www.youtube.com/watch?v=xxdwBqyt9wU)

| 07.2 sürümü | Sonuç |
|---|---:|
| 500 test penceresinde ortalama mutlak hata (MAE) | 0,524402 °C |
| En iyi basit yönteme göre MAE azalması | %14,10 |
| O1 CPU’da özellik çıkarma ve tahmin, ortalama | 0,786134 ms |
| İkinci kartta üç canlı koşunun ortalama MAE’si | 0,7074 °C |

## Problem ve kullanım senaryosu

Bir uç cihazda görüntü sınıflandırma işi başladığında işlemci yükü hızla artabilir. İş planına erişimi olmayan operatör, sıcaklığın hangi yönde değiştiğini ve tahminin yük değişimlerine nasıl tepki verdiğini izlemek ister. ThermoSense, anlık ölçümü kısa vadeli bir öngörüyle tamamlar. Yük değiştiğinde hatanın ne kadar büyüdüğü de görünür.

Her saniye için hedef, **tam 30 saniye sonra** üç işlemci bölgesinde ölçülen sıcaklıkların en yükseğidir. Aradaki 30 saniyenin tepe değeri ayrı bir ölçümdür. Sistem fanı, işlemci frekansını veya iş sırasını değiştirmez. Aşırı ısınmaya karşı koruma sağlamaz.

## Donanım düzeneği

[Ölçüm ve veri akışı](docs/duzenek.md) O1’in yerleşik sensörlerini kullanır. Harici kamera veya sensör gerekmez.

- **Tahmin** için Linux sysfs üzerinden alınan üç SoC sıcaklığının son 11 okuması kullanılır. Modele görev planı, mutlak saat, dosya adı ya da gelecekteki ölçümler verilmez.
- **İzleme ekranı** kartın HDC2010 sıcaklığını, bağıl nemi, fan devrini ve işlemci yükünü de gösterir. Bu bilgiler 30 saniyelik modelin girdileri arasında yer almaz.
- **O1’in CPU’su** ölçümleri okur, özellikleri çıkarır, tahmin üretir ve zamanı gelen hataları hesaplar. Uzak ekran sonuçları görüntüler. İnternet, TIDL ve ONNX Runtime model çıkarımı için gerekli değildir.

## Kurulum ve çalıştırma

### Jüri ölçümü

[Resmî kılavuzdaki](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/task) referans depoyu ve ortamı hazırlayın. Depo kökünde şablonu kontrol edin ve ağ yalıtımlı ölçümü başlatın.

~~~bash
python3 olcum/kontrol.py --takim morve
sudo python3 olcum/calistir.py --takim morve
~~~

Takımın [değerlendirme betiği](degerlendir.sh), [değerlendiriciyi](src/evaluate.py) ve paket içindeki modeli kullanır. Ölçüm çıktısında `metrik_adi=MAE_30s_C` ve `ornek_sayisi=500` beklenir. Sonuçlar referans deponun `sonuclar/` dizinine yazılır. Tahminlerin ve referans yöntemlerin hesaplanması için Python 3.10 veya üzerinin standart kitaplığı yeterlidir.

### Canlı çalışma

Normal kullanıcı hesabında depo kökünden başlatın.

~~~bash
cd takimlar/morve
python3 -B -S src/live.py --seconds 150
~~~

İlk tahmin 11. okumada, ilk 30 saniyelik hata 41. okumada görünür. Tarayıcı ekranı için aynı takım klasöründen ayrı bir çalıştırma başlatın.

~~~bash
python3 -B -S src/live.py --port 8765
~~~

Kartın tarayıcısında [yerel izleyiciyi](http://127.0.0.1:8765/) açın. Sunucu yalnız yerel adrese bağlanır. Canlı okumalar `LIVE`, kayıt oynatımı `REPLAY` etiketi taşır.

## Model

**Birincil model** 30 saniye için Gradient Boosting regresyonudur. Son 11 okumada her bölgenin ve anlık maksimumun son değeri, 5 ve 11 örneklik ortalamaları, doğrusal eğimi, ilk ve son değer farkı ve değişim aralığı hesaplanır. Bu 24 özelliğe son okumada en sıcak ve en soğuk bölge arasındaki fark eklenir. [Çıkarım kodu](src/predict.py), [model dosyasındaki](model/forecast.json) 64 karar ağacını çalıştırır. Azami ağaç derinliği 2, öğrenme oranı 0,06, yaprak başına en az 8 örnek ve rastgelelik tohumu 71’dir.

**Veri ve model seçimi.** İlk O1’de 60 saniyelik sensör kontrolünü sırasıyla 1.500 saniye eğitim, 600 saniye doğrulama ve 720 saniye test izledi. Her bölümde görüntü sınıflandırma, düşük yük ve soğuma dönemleri farklı sıralarda uygulandı. Bir örneğin geçmişi ve gelecek etiketi aynı bölümde kaldı. Her tahmin ufku için Ridge, Gradient Boosting ve iki gizli katmanlı (12 ve 6 nöron) çok katmanlı algılayıcı (MLP) adayları arasından doğrulama MAE’si en düşük model seçildi. Test sonuçları hesaplanmadan önce ağırlıklar sabitlendi.

**Eğitim.** [Eğitim betiği](training/train.py) Windows x86-64, Python 3.14.0, NumPy 2.3.4 ve scikit-learn 1.7.2 ile çalıştırıldı. Eğitim süresi ayrıca ölçülmedi. [Eğitim bağımlılıkları](training/requirements.txt) çıkarımdan ayrıdır. Eğitim ve doğrulama ham kayıtları bu klasörde bulunmaz. Jüri, model dosyası ve etiketli örneklerle yeniden eğitim yapmadan ölçümü tekrarlayabilir.

**Örnekler.** İlk karttaki 680 geçerli test başlangıcından 500’ü hata değerlerine bakılmadan zamana göre eşit aralıklarla seçildi. [Her CSV](test-seti/ornekler/) 11 satır ölçüm içerir. [Etiket dosyası](test-seti/etiketler.csv) her dosyayı 30 saniye sonra ölçülen maksimum sıcaklıkla eşler. Bitişik pencereler örtüşür. Dolayısıyla 500 pencere tek bir kayıt dizisinden gelir.

## Sonuçlar

MAE, bir tahminin ölçümden ortalama kaç derece saptığını gösterdiği için ana ölçüttür. Küçük değer daha iyidir. RMSE büyük hatalara daha fazla ağırlık verir. Mutlak hatanın 95. yüzdelik değeri (p95), yüksek sapmaların büyüklüğünü gösterir.

### Teslimdeki 500 test örneği

İkinci O1, ilk karttan gelen aynı 500 pencereyi çevrimdışı puanladı. Her yönteme aynı gözlem geçmişi verildi.

| Yöntem | 30 saniyelik MAE |
|---|---:|
| **ThermoSense 07.2** | **0,524402 °C** |
| Son 5 örneğin ortalaması | 0,610498 °C |
| Son 11 örneğin ortalaması | 0,629496 °C |
| Son ölçüm | 0,629714 °C |
| 11 örnekten doğrusal eğilim | 1,278501 °C |

En iyi basit yönteme göre MAE **%14,10** azaldı. Modelin RMSE’si **0,691989 °C**, p95 mutlak hatası **1,359346 °C** oldu.

### O1 üzerinde tekrarlanabilirlik

17 Aralık 2026’da [resmî ölçüm kodu](https://github.com/t3gemstone/challenge-01/tree/4b76cf77bb9aae4140ffec2facc717f4a0ac3b27/olcum) aynı veri ve modelle çalıştı. Süreler pencere başına özellik üretimini ve 30 saniyelik tahmini kapsar. CSV okuma, sensör bekleme ve ekran çizimi hariçtir.

| Koşu (TSİ) | Ortam | Ortalama | p95 |
|---|---|---:|---:|
| 15.31 | Normal kullanıcı, Edge AI kurulu değildi | 0,774166 ms | 0,836890 ms |
| 15.37 | Normal kullanıcı, Edge AI kurulu değildi | 0,766849 ms | 0,825452 ms |
| **19.21** | **Resmî sudo komutu, Edge AI 11.0 kurulu** | **0,786134 ms** | **0,870508 ms** |

Son provada şablon ve ağ yalıtımlı ölçüm kontrolleri geçti. Kart eMMC üzerinde **Gemstone Minimal v2026.2**, Ubuntu 22.04.5 LTS, aarch64 ve Python 3.10.12 çalıştırıyordu. Kılavuzdaki **Minimal v2026.1** imajında bire bir doğrulama yapılmadı. Üç koşu aynı test örneklerini kullanır. Süre farkları tek bir yazılım bileşenine bağlanamaz.

### İlk kartta tam kronolojik test

| Ufuk | Seçilen model | n | MAE °C | RMSE °C | p95 °C | 5 örnek ortalaması MAE °C | MAE azalması |
|---|---|---:|---:|---:|---:|---:|---:|
| 10 sn | Gradient Boosting, üç bölge | 700 | 0,3687 | 0,4834 | 0,9535 | 0,3658 | −%0,78 |
| 30 sn | Gradient Boosting, üç bölge | 680 | 0,5135 | 0,6829 | 1,3723 | 0,5973 | %14,03 |
| 60 sn | Ridge, altı kanal | 650 | 0,5038 | 0,6401 | 1,2749 | 0,7903 | %36,25 |

### İkinci kartta üç canlı koşu

Aynı ağırlıklarla, aynı iş sırasını üç kez 25’er dakika uyguladık. Her koşuda 1.500 okuma, sekiz CPU işi ve 30 saniye için 1.460 karşılaştırma vardı. Altı kanalda eksik okuma olmadı. İlk on ölçüm geçmişi oluşturdu. Son 30 tahminin hedef zamanı kayıt sonrasına düştü.

| Koşu | 07.2 MAE | 07.2 RMSE | 07.2 p95 | Son değer MAE | İş planını bilen tablo MAE |
|---|---:|---:|---:|---:|---:|
| Ana kayıt | 0,7049 | 0,9198 | 1,9944 | 0,8201 | 0,5100 |
| İlk tekrar | 0,7437 | 0,9569 | 1,9490 | 0,8147 | 0,4787 |
| İkinci tekrar | 0,6737 | 0,9063 | 2,1166 | 0,7917 | 0,5225 |

Tüm hatalar °C cinsindendir. Toplam 4.380 eşleşmede ortalama MAE yaklaşık 0,7074 °C oldu. En güçlü plansız basit yöntem olan son değere göre hata yaklaşık **%12,54** azaldı. İş sırasını bilen tablo üç koşuda da daha iyi sonuç verdi. Bu tablo, son beş ölçümün ortalamasına eğitimde aynı iş parçacığı sayısı ve aynı beş saniyelik zaman dilimi için gözlenen ortalama sıcaklık değişimini ekler. 07.2 bu planı görmez.

Yeni karttaki hata ilk kartın test hatasından yüksekti. Özellikle yük geçişlerinde önceden bilinmeyen işler tahmini zorlaştırır. İki kart ve tekrarlanan tek bir iş sırası, farklı iş türlerine ve soğutma koşullarına genelleme güvencesi vermez.

**Kısa canlı kontrol.** Son provada 150 saniyede 150 ölçüm, 140 tahmin ve 110 eşleşme kaydedildi. Eksik veya yinelenen saniye yoktu. Bu çalışma yalnız işlev kontrolü için kullanıldı.

## Demo videosu

[YouTube’da izle](https://www.youtube.com/watch?v=xxdwBqyt9wU)

O1’in canlı ekran kaydında sıcaklık, tahmin ve hata her saniye güncellenir. Alt yazı şeridi tek bir tahmini izler. **00:12** anında model **41,217 °C** öngörür. Tam 30 saniye sonra, **00:42** anında kartın en sıcak bölgesinde **40,845 °C** ölçülür. Bu örneğin mutlak hatası **0,372 °C** olur. 500 örneklik değerlendirme sonuçları yukarıdaki tabloda ayrıca verilmiştir.

Gösterimdeki A3 görüntü sınıflandırma işi işlemci yükünü değiştirir. Özel kayıt ekranı iş planını izleyiciye gösterir. Takım klasöründeki terminal ve tarayıcı izleyicisi aynı tahmin modelini kullanır. Jüri betiği A3 işini çalıştırmadan kayıtlı örnekleri puanlar.

## Bu yarışmadaki katkı

MORVE, O1’e özel sensör okuyucusunu, zaman sıralı model seçimini, standart Python ile çevrimdışı çıkarımı ve geçmiş tahmini gerçekleşen ölçümle eşleştiren ekranı bu yarışma için geliştirdi. Ağırlıklar ikinci kartın verileriyle yeniden ayarlanmadan sınandı.

## Kullanılan yapay zekâ araçları

OpenAI Codex ve ChatGPT uygulama geliştirme, veri işleme, deney yürütme, doğrulama ve belgelemede kullanıldı.

## Takım ve lisans

- **Takım** MORVE, bireysel başvuru
- **Takım kaptanı ve tek üye** [HIZMALI](https://github.com/HIZMALI)
- **Danışman** Yok
- **Lisans** [MIT](LICENSE). Sensör verisini ve tahmin modelini MORVE üretti.
- **Üçüncü taraf yazılımı** Eğitimde [NumPy](https://numpy.org/doc/stable/license.html) ve [scikit-learn](https://scikit-learn.org/stable/about.html) kullanıldı. İkisi de BSD 3-Clause lisanslıdır. Çıkarım ve değerlendirme için üçüncü taraf ağırlık veya veri seti gerekmez. Ayrı A3 yükü ve görüntüleri teslim klasörüne dahil değildir.
