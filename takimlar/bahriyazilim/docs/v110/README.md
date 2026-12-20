# STABIL V1.10 · Bir ölçüm için ne kadar beklenmeli?

[Karar paneli](../../STABIL-V110.html) · [On test grubu](comparisons.csv) · [173 isteğin dökümü](requests.csv) · [85 km kararları](route85.csv)

**85 km seyirde 20 doğru ve 0 hatalı erken öneri aldık. H2OmniX’te 173 isteğin 2’sine doğru erken öneri verebildik.** Sayılar O1-11 işlemcisinde, önceden kaydedilen hareket örnekleriyle ölçüldü. Eşik 1,50 °/s. Tahmin yolunda seçilen hedeften önce on örnek hazırlık süresi var. Önceki sürümün dokuz adayını ve en çok 900 ms bekleme koşulunu koruduk.

## 85 km’de 18’den 8’e neden düşmüştük?

V1.9’un zamanlayıcısı V1.8 ile aynı anları seçti. Karar değişikliği, önerinin onaylandığı adımda oldu. V1.8’de onaylanan 19 isteğin 11’ini yeni aşım skoru engelledi. Yedisinde belirsizlik payı da fazlaydı. Böylece bir yanlışın önüne geçerken on doğru öneri kaybettik.

| Sürüm | Doğru | Hata | Açıklama |
|---|---:|---:|---|
| V1.8 | 18 | 1 | Başlangıç karşılaştırması |
| V1.9 | 8 | 0 | Öğrenilen hata payı ve risk denetimi |
| V1.10 | 20 | 0 | Kapanmış hedeflerin hatalarıyla ayarlanan Wave payı |

V1.10’da sensör yalnız blok ortalaması sağladığında iki ağın ve fizik modelinin ortak tahminini koruyoruz. Wave ağının nokta ve üst tahmini arasındaki farkı, en fazla 48 tamamlanmış isteğin hatalarıyla güncelliyoruz. Ayrı risk skoru inceleme için kaydediliyor. Yeni üst sınır 1,50 °/s’yi geçerse veya zamanlayıcılar aynı hedef üzerinde anlaşamazsa onay çıkmıyor. 100 Hz ham veri yolunun denetimi ayrı. Kuralın seçimi tekne adına bağlı değil.

**Önceki 8 doğru öneri korundu, kaybolan 10 doğrunun 8’i geri geldi, 4 yeni doğru eklendi.** V1.8’e göre iki eski doğru hâlâ eksik. 1.910 istekte 143 erişilebilir sakin an vardı. Bunların 90’ında zamanlayıcının seçtiği an da uygundu. 20 onay bu 90’ın içindedir. Saat damgası olmayan bu 40 Hz kaynakta süreler nominaldir. [Pay ve risk denemeleri](ext/README.md) · [Her değişen hedef](ext/changes.csv)

## H2OmniX’te 173 isteğin dağılımı

| Durum | İstek |
|---|---:|
| Dokuz adayın hiçbirinde yeterince sakin bir an bulunmadı | 154 |
| Sakin bir aday vardı, zamanlayıcı başka bir an seçti | 10 |
| Seçilen an uygundu, belirsizlik yüzünden sistem çekimser kaldı | 7 |
| Uygun anı önceden onayladı | 2 |

Olasılığın alt sınırını tek başına 0,50’ye indiren altı eksenli deneyde **7 doğruya 6 yanlış** düştü. Bu ayarı kullanmadık. Yeni ek onay, önceki iki saniyedeki yirmi blokta hareketin medyanı en az 3 °/s olduğunda devreye girebilir. Son dört blokta hareket azalmalı ve son blokta ilk kez 1,50 sınırının altına ya da sınıra inmelidir. Aynı adayın kısa jiroskop tahmini, Wave tahmini ve 200 örneklik altı eksenli ağ birlikte denetlenir. Altı eksenli ağın üst tahmini de sınırı geçemez. Aynı hedefte anlaşmazlık varsa yeni onay verilmez. Yalnız izleme amaçlı işaretler ölçüm izni üretmez.

| Kayıt ve istek | Hedefte RMS | Zaman ağırlıklı 100 ms | İkinci jiroskop | Üçüncü jiroskop |
|---|---:|---:|---:|---:|
| DMIAN-01 · 569, yeni | 1,077 | 1,048 | 1,105 | 1,114 |
| DMIAN-03 · 169, korunan | 0,816 | 0,795 | 0,787 | 0,780 |

Tüm değerler °/s. Yardımcı jiroskoplar aynı tekne üzerindedir. Sadece sonradan kontrol için kullanıldılar. Birbirine yakın ölçümler yeni bir seyrin yerine geçmez.

### Başlangıç zamanı değiştiğinde

Aynı beş kayıtta isteğin başlangıcını birer örnek kaydırdık. 500 başlangıç düzeni **84.005 örtüşen istek** üretti. İlk azalma kuralı 27 ek öneride 6 hata yaptı. Bunun üzerine eşik altına ilk geçiş koşulunu ekledik. Bu karar aynı kayıtlar incelendikten sonra verildi. Son kuralda 14 ek öneri 8 farklı hedefe karşılık geldi, bunlarda hata görülmedi. Diğer karar yolundan 15 hatalı öneri kaldı. Toplam 48 önerinin 33’ü doğru ve 15’i hatalıydı. Tekilleştirince 20 hedefin 6’sı hatalı. Sabit 173 istekte sıfır hata, farklı başlangıçlarda güvenilirliğin kanıtı değildir.

[İlk kuralın karşı örnekleri](challenge/README.md) · [İlk tarama](pilot-phases/summary.json) · [Son tarama](shifts/summary.json) · [Kaydırılmış kararlar](shifts/offers.csv) · [Altı eksenli ağ](refine/README.md) · [81 aday denemesi](slide/README.md)

## Sürekli kayıt yapan araçlar

Bir sensör sürekli kayıt tutuyorsa uygun kesiti kapandıktan sonra ayırabiliriz. İstekten itibaren 900 ms içinde hazır olan veriyi sayıyoruz. Ölçümü başlatmak için önce komut bekleyen sensörde bu seçenek kullanılamaz.

| Çalışma biçimi | 173 istekte sonuç | Yorum |
|---|---:|---|
| Erken öneri | 2 | İki hedef için de karar önceden teslim edildi |
| Sabit on örneklik tampon | 17 | Uygun 19 hedefin ikisi kapandığında süre dolmuştu |
| Kayan 100 ms ve son on örnek birlikte | 16 | Her iki hareket hesabı da sınır içinde |
| Erken öneri ve kayan kayıt aynı işlemde | 16 farklı istek | Erken onaylı iki istek de 16’nın içinde |

Kayan kayıt için 85.500 örneği sırayla verdik. Her adımda yalnız o ana kadar alınan ölçümleri kullandık. Örnekler arasındaki dönme hızını son gözlenen değerde sabit varsaydık. Yalnız başına çalışırken 11.361 aday sonu denetlendi. En geç teslim 878,24 ms oldu. Etkin istek dışında bir zaman damgası düzensizliği nedeniyle tampon sıfırlandı. Eşzamanlı testte önceki paketin işlem yükü sonraki pakete aktarıldı. Buradaki fayda, sakin anda alınmış jiroskop pencerelerini seçebilmektir. Başka bir sensörün doğruluğuna gerçek etkisi ayrıca ölçülmelidir.

[Sabit tampon](buffer/README.md) · [Kayan pencere](window/README.md) · [Kartta ortak akış](board/joint/summary.json) · [İstek başına sonuç](board/joint/events.csv)

## Kısa hazırlık seçeneği

Bir başka ağ sekiz ek örnek okuduktan sonra yalnız iki hazırlık örneği bırakıyor. O1-11’de CANOE’nin 1.032 isteğinde 659 zamanında doğru ve 2 yanlış sonuç verdi. H2OmniX 01–05’te bu yol yalnız bir öneriye ulaştı. Daha esnek izleme ayarı beş uygun hedef işaretledi, ancak ikisinde 20 ms hazırlık payı kalmadı. İki örneğin kaç milisaniye süreceği baştan kesin bilinmediğinden süre hesabı yalnız sonradan denetlenebilir. Bu sonuçlar ana yönteme eklenmedi.

## Kart doğrulaması

O1-11 CPU, Python 3.10, NumPy 1.26.4 ve ONNX Runtime 1.16.3 kullanıldı. Resmî betiğin V1.10 girişini kullanan ayrı çalıştırması 3.286 istekte 2.231 doğru ve 18 hatalı öneri, ilk fırsata göre %14,6452 hareket azalması verdi. Hareket azalması her seçilen anı içerir. Çalışma süresi, son karar adımının gecikmesi ve gerçek ölçüm bekleme süresi birbirinden farklıdır.

Kart ve yerel işlemci 12.496 istekte aynı hedefi seçti ve aynı onay kararını verdi. V1.9’un 6.411 doğru önerisi korundu. 85 km’de 12, MITO’da 6, Valkyrie’de 3 ve H2OmniX’te 1 ek doğru öneri geldi. Toplam 6.433 doğru ve 40 yanlış öneri var. Tekrarlanan seyirler ve önceden görülen kesitler bağımsız örnekler değildir. Toplu testteki hedef bekleme sınırı ile son hesaplama süresi ayrı ölçüldü. 34 son adım 20 ms’yi aştı. Yedisi CANOE’deki olumlu kararlardı. Bu nedenle toplu işlemdeki onay sayısı, süre korumalı bir aygıtın teslim sayısı olarak okunmamalı.

İlk seri denemede yeni öneri doğru olmasına rağmen 21,70 ms’de hazır oldu ve zaman koruması teslimi engelledi. 20 ms sınırını koruduk. Matematiksel işlemleri tek bir ONNX grafiğine aldık. Kararı etkilemeyecek belirsizlik hesaplarını onaydan sonraya bıraktık. Kapanan örneklere ait kopyalar saklandığı için geri besleme aynı hesapla üretilir. Altı eksenli ağ uygun bir düşüşte paralel çalışır. Aynı örnekleri birden çok kez dönüştürmemek için girişte doğrulanmış tek bir tampon kullanılır.

| Tekrar | Teslim edilen doğru / hatalı | Son kararda p95 | En uzun işlem |
|---|---:|---:|---:|
| [1](handoff/summary.json) | 2 / 0 | 15,13 ms | 19,40 ms |
| [2](handoff2/summary.json) | 2 / 0 | 15,47 ms | 17,98 ms |
| [3](handoff3/summary.json) | 2 / 0 | 15,16 ms | 20,10 ms |

Üçüncü tekrarın tek 20 ms aşımı çekimser bir kararda ölçüldü. Her tekrarda iki olumlu öneri de zamanında teslim edildi. Üç tekrar aynı kayıtları kullandı. Önceki denemelerdeki süre aşımlarını [deney klasöründe](experiments/) sakladık. Paralel test yükü ve işletim sistemi zamanlaması ölçümleri etkileyebilir.

**Canlı sensör sınırı** — ICM-20948 [üç denemede 0x00 döndürdü](board/imu.txt). Beklenen kimlik 0xEA. Kimlik kontrolü geçilmediği için canlı IMU ile doğrulama yapılamadı. Kart gerçek donanımdır ve testte seyir kayıtları yeniden oynatıldı. Bu sürümde hızlandırıcı ölçülmedi. [Kartta 11 kontrol](board/parity.log) ve yerelde 408 birim testi geçti.

[Resmî çıktı](board/v110-durum.json) · [Kart ölçüm tablosu](board/metrics.json) · [Kısa hazırlık deneyi](ready/README.md) · [Kısa hazırlığın kart sonuçları](board/late/summary.json)

## Yeniden çalıştırma

Takım klasöründe Python 3.10 veya üstü, NumPy ve ONNX Runtime ile çalıştırın. Çalıştırmadan önce tek iş parçacıklı sayısal kitaplık ayarlarını koruyun. Yeni çıktı dizinleri seçin.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m training.check110 --full
python3 -B -m training.pipeline110 run/erken
python3 -B -m training.paired110 run/ortak
python3 -B -m training.shifts110 run/kaydirma --jobs 2
python3 -B -m unittest discover -s tests
bash degerlendir-v110.sh
```

Daha eski sürümün dosya bütünlüğü için `degerlendir.sh` korundu. V1.10 değerlendirmesi için `degerlendir-v110.sh` kullanılır. Kartta yarışma betiği ayrı çalışma kopyasında bu girişe yönlendirildi. Ölçümler cihazın CPU’sundaki sonuçlardır. Yarışma puanı ya da yeni bir tekne üzerinde bağımsız doğrulama anlamına gelmez.
