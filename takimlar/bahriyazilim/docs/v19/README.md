# Bahrirota STABIL V1.9

**Amaç** İnsansız deniz aracında ölçüm zamanını seçerken kısa bir sakinliği önceden fark etmek ve hareket sınırı aşılacaksa öneriden kaçınmak. Karar, üç eksendeki açısal hızın yaklaşık 100 ms’lik hedefteki RMS değeri içindir. Bu ölçüt, sonarın veya bir kameranın hata miktarını doğrudan ölçmez. Uygulama eyleyici çalıştırmaz.

[Karar paneli](../../STABIL-V19.html) · [Eşli sonuçlar](comparisons.csv) · [O1-11 kayıtları](board/metrics.json) · [Yarışma betiği çıktısı](board/v19-durum.json) · [Bileşen deneyleri](ablation/README.md)

## H2OmniX’te ilk erken öneri

V1.8, 173 isteğin 9’unda sakin bir anı seçmiş, hiçbirine onay vermemişti. V1.9 aynı ölçüm anlarını korudu. İlk dokuz adayda **19 isteğin** en az bir uygun hedefi vardı. Seçilemeyen onuncu adım da sayılsaydı bu sayı 20 olurdu. V1.9 bir isteği doğru onayladı, 172’sinde çekimser kaldı. Erişilebilir 19 fırsatın 10’unda seçilen an uygun değildi. Uygun seçilmiş diğer 8 hedefin 6’sında hareket tahmini yüksekti, 2’sinde destek yetersizdi. Bir isabet, erişilebilir fırsatların yaklaşık %5,3’ü demektir. Farklı tekneye uyum açık bir araştırma sorusu olarak kalıyor.

DMIAN-03’te istek 169. blokta başladı. 170. blok sonunda karar verildi. 171. blok hazırlığa ayrıldı. 172. blokta hareket **0,816 °/s** oldu. Diğer iki IMU aynı anda 0,787 ve 0,780 °/s gösterdi. Yalnız ilk IMU modele girdi. Düşük frekanslı tahmin 1,429 °/s, üst tahmin 2,345 °/s idi. Ham jiroskop modeli 1,058 °/s, üst tahmin 1,457 °/s ve 0,922 skor üretti. Aynı hedefin düşük frekanslı nokta tahmini ve ham jiroskop üst tahmini birlikte sınırı sağladı. Tek başına 0,98 eşiğini kullanan ham model bu anı kaçırdı. Birleşik risk ağının bu örnekteki yaklaşık 0,826 aşım skoru yüksek kaldı. İki yolun olasılıkları birbirinin tamamlayıcısı sayılmaz.

**Ne kadar tekrarlanıyor?** Beş kaydın her birinde başlangıcı birer blok kaydırarak 50 başlangıcı da [aynı kodla denedik](hf/integrated/summary.json). Örtüşen 8.513 istekte beş isabet ve iki hatalı öneri vardı. İki hata da DMIAN-03 hedef 349’a aitti. Üç farklı fiziksel hedefe inildiğinde iki isabet ve bir hata kaldı. Daha önce görülmüş bu sonuçlar bağımsız doğrulama veya doğruluk garantisi sunmuyor. [Ham modelin ayrıntıları](hf/README.md) ve [başlangıçlara göre sonuçlar](hf/integrated/phase.csv) bu ayrımı gösteriyor.

## Aynı isteklerde karşılaştırma

Aşağıdaki ikililer **doğru / hatalı öneri** sayılarını gösterir. Hatalı öneride gerçekleşen hareket 1,50 °/s üzerindedir. İki sürümde de önerilen hedef için 900 ms ek bekleme sınırı aşılmadı. Bu tabloda gerçek işlem süresiyle teslim koruması ayrıca incelenir.

| Kayıt | İstek | V1.8 | V1.9 |
|---|---:|---:|---:|
| Ana kıyas | 3.286 | 2.204 / 27 | **2.231 / 18** |
| CANOE dört kesit | 1.032 | 486 / 13 | **533 / 7** |
| CANOE son kesitler | 561 | 44 / 5 | 53 / 5 |
| CANOE devam | 859 | 606 / 11 | 602 / 8 |
| H2OmniX 01–05 | 173 | 0 / 0 | 1 / 0 |
| H2OmniX 12–13 | 182 | 88 / 1 | 84 / 0 |
| 85 km seyir | 1.910 | 18 / 1 | 8 / 0 |
| MITO 31 | 535 | 6 / 0 | 1 / 0 |
| Valkyrie VI | 1.106 | 44 / 2 | 49 / 2 |
| Seafar | 2.852 | 2.849 / 0 | 2.849 / 0 |
| Toplam | 12.496 | 6.345 / 60 | **6.411 / 40** |

V1.9 ile 315 yeni isabet kazanıldı, 249 eski isabet kaybedildi. 36 eski hata önlendi, 16 yeni hata oluştu. Sakin Seafar kaydı toplamı etkiliyor. Aynı teknelerin çeşitli kesitleri ayrı gruplarda bulunduğundan 12.496 bağımsız deney varsayılmamalı. Birleşik yöntemin seçimi önceden incelenen sonuçlardan etkilendi. Hatalar azalırken her grupta daha fazla fırsat yakalanmadı. Özellikle 85 km seyir ve MITO’daki çekimserlik artışı izlenmeli.

## Beş değişiklik

1. **Tahmin hatası ve sınır aşımı.** [İkinci ağ](../../training/fit19.py), ayrı ağırlıklarla hem tahminin göreli mutlak hatasını hem de hareketin sınırı aşma skorunu öğrenir. İlk ağ 119.565 eğitim penceresiyle, ikincisi 23.481 geliştirme penceresiyle çalıştı. Bu sayılar örtüşen pencerelerdir. Eğitim ve geliştirme için ayrılmış seyirler [kayıtlıdır](fit.json).
2. **Belirsizliğin güncellenmesi.** Yalnız kapanmış son 48 hedefin standartlaştırılmış hata dağılımı kullanılır. İlk sekiz gözlemde sabit çarpan korunur. Sonrasındaki üst kuyruk ve son sekiz gözlemdeki büyük hatalar güvenlik payını günceller. [1.262 ayar isteği](calibration.json) V1.7 zamanlarıyla değerlendirildi. Düşük frekanslı yolun çarpanı 1,0 ve risk sınırı 0,20 seçildi.
3. **Aynı hedef için uzman karışımı.** V1.8 ölçüm anını seçer. V1.7, V1.6 ve fizik tahminlerinin hareket koşullarına göre ağırlıkları toplamı birdir. Kaynak adı veya seyir numarası girdi olamaz. Başka anda karar vermiş bir yöntemin tahmini, seçilen ana taşınmaz. Gerekirse o an için yeniden hesaplanır.
4. **Ham örnekleri kullanma.** 6.093 istekte 100 Hz jiroskop verisine erişildi. Son 80 örnek, beşer örneklik 16 bölümde incelenir. Dört ağ hareketi, üst tahmini ve uygunluk skorunu verir. Kullanılmayan sonraki 10 örnek hazırlık için kalır. [4.706 ek isteğin](raw/README.md) ham geçmişleri aynı arşivlerden yeniden çıkarıldı. Diğer 1.387 istekte mevcut konumsuz kesitler kullanıldı. Ham veri yoksa ayrı blok yolu çalışır. Eksik sinyal sıfırlarla doldurulmaz.
5. **Fiziksel salınım.** [Sönümlü harmonik model](../../src/fusion19.py) son 20 vektörle açısal hızın ortalama çevresinde salınımını tahmin eder. İki adım ileri öngörüye blok içi hız değişimi eklenir. Her adımda sönüm 0,97’dir. Bu yaklaşık hareket modeliyle teknenin hidrodinamik katsayılarını veya denizin dalga yüksekliğini ölçmüyoruz.

**Karar kuralı.** Ham yol, 100 Hz skorunun en az 0,90 ve V1.7 nokta tahmininin en çok 1,50 °/s olmasını birlikte ister. Ham üst tahmin sınırı sağlıyorsa kabul düşünülebilir. Tamamlanmış en az 12 istek varken son en fazla 24 istekte V1.8 üst tahminlerinin dörtte birinden azı sınır içindeyse ek olarak V1.8 onayı veya 0,98’lik ham model onayı gerekir. İkinci bir kabul yolu aynı başlangıç koşullarıyla birleşik risk ve uyarlanmış üst tahmini birlikte denetler. Yalnız blok bulunan kayıtlarda bu iki denetim ve V1.8’in aynı hedefteki uyuşmazlık engeli uygulanır. [Karar kodu](../../src/team19.py) ve [ağırlıklar](../../model/v19/policy.json) pakettedir.

**Neden ilk sürümü eledik?** Yüksek skoru görür görmez ölçüm anını erkene çekmek ana kıyası 2.176 doğru ve 40 hatalı öneriye düşürdü. [İlk denemenin yerel sayıları](early.json) korunuyor. Son kural alternatifleri eski sonuçlara da bakılarak seçildi. Test etiketi anlık karara girmiyor. Bu durum ölçülen genelleme başarısındaki seçim yanlılığını ortadan kaldırmıyor.

**Katkı sınaması.** 100 Hz bilgisi kaldırıldığında ana kıyas 2.059 / 21, H2OmniX 01–05 ise 0 / 0 verdi. Yalnız Wave tahmininin kullanıldığı karışım kontrolü genel toplamda 6.412 / 39 elde etti. Bu nedenle her yeni bileşenin tek tek üstünlük sağladığını söyleyemeyiz. [Sekiz yolun karşılaştırması](ablation/README.md) isabet ve hata değişimini birlikte gösterir.

## O1-11 üzerinde ne doğrulandı?

**Oturum ve kapsam.** Aynı randevu içinde, ARM64 CPU, Python 3.10, NumPy 1.26.4 ve ONNX Runtime 1.16.3 ile çalışıldı. Bağımlılıklar geçici kullanıcı dizinine kuruldu. Sistem paketleri, kart ayarları ve teslim deposu değiştirilmedi. TIDL veya bir hızlandırıcı ölçümü yapılmadı. Yerel doğrulama Apple Silicon üzerinde Python 3.12 ve ORT 1.21.0 kullandı.

- **Yarışma ölçümü.** Değiştirilmemiş ölçüm betiği, V1.9 girişinin geçici kopyasında [başarılı sonuç](board/v19-durum.json) verdi. Çalışma 181,28 saniye sürdü. İstek başına toplam hesap süresi ortalama 51,78 ms, 95. yüzdelikte 82,09 ms idi. Önceki koşudaki 64,62 ve 129,83 ms ile karşılaştırma doğrudan hız garantisi vermez. İşlem süresine gölge hesaplar dahildir, fiziksel bekleme dahil değildir. İlk adaya göre ortalama hareket azalması %14,645175 ile aynı kaldı. Bu değer yarışma puanı değildir.
- **Son karar adımı.** Tek başına ölçülen 3.286 istekte son adımın 95. yüzdeliği 16,94 ms oldu. Dokuz adım 20 ms’yi aştı. Bunların beşi doğru bir olumlu öneriydi. Yalnız son adım maliyetiyle bu beşini çıkarmak en fazla 2.226 isabet bırakır. Sensörden uygulamaya tüm maliyetler eklenince sayı daha da düşebilir. Ana tablodaki 2.231, kayıt zamanındaki hedef başarısıdır. [Ham yarışma çıktısı](board/official.npz) bu ayrımı denetlemeye izin verir.
- **Kesintisiz kayıt tekrarı.** [85.500 gerçek jiroskop örneğini](flow/data.md) kartın [zaman korumalı uygulamasında](../../src/fast19.py) işledik. İstekler ve hedefler gerçek göreli zamanlarını korur. İki blok arasındaki boş bekleme hızlandırılmıştır. [Eşzamanlı yükte](board/flow1-summary.json) bir karar iptal edildi. Tek doğru olumlu öneri 17,53 ms’de teslim edildi. [Tek başına](board/flow2-summary.json) 173 kararın tümü bütçeye uydu. Son adımın medyanı 16,01 ms, 95. yüzdeliği 17,34 ms, en uzunu 19,51 ms idi. Doğru öneri 16,06 ms’de teslim edildi. Son örnek ile hedef başlangıcı arasındaki 135,11 ms’den yaklaşık 119,05 ms kaldı. Bu, örneklerin aynı hızla canlı donanımdan alınabildiğini kanıtlamaz.
- **Uzun kayıt.** O1-14’ün daha önce kaydedilmiş sabit konum günlüğü O1-11’de hızlandırılarak [88,82 saniyede işlendi](board/stable19-summary.json). 90 dakikalık kaydın 53.979 bloğunda 1.080 istek, 1.076 doğrulanan teslim, bir iptal, üç tamamlanmamış istek ve 6 eksik saat adımı görüldü. Teslimlerde aşım yoktu. Sabit kayıt denizdeki yanlış öneri oranını ölçmez.
- **Canlı IMU.** ICM-20948 kimlik denetimi beklenen 0xEA yerine [0x00 döndürdü](board/imu-errors.txt). Sürücünün donanım koruması atlanmadı. Bu randevuda sensörden yeni hareket verisi elde edilmedi. Kayıttan işlem ile fiziksel sensörden akış ayrı tutuldu.

**Yük altındaki sınırlar.** Birleştirilmiş yolun on grubu birlikte ele alındığında 12.496 son karar adımının 316’sı 20 ms’yi aştı. Bunlardan 96’sı olumlu öneriydi. Bu 96 önerinin 93’ü kayıt etiketinde doğru, üçü hatalıydı. Bu değerler farklı işlem yüklerindeki son adımı ölçer. Canlı uygulamada süre ve tek kullanım denetimi ayrıca gerekir. H2OmniX’te karıştırılmaması gereken üç farklı ölçüm var. Toplu yeniden oynatmada tek doğru önerinin hesap süresi 19,20 ms, teslimi de içeren akışta eşzamanlı yükle 17,53 ms, tek başına 16,06 ms oldu.

**Uygulama girişi.** [FastDelivery](../../src/fast19.py) tekrarlanan ham paketleri denetler ve çıkarım hatasında yeni bir akış başlatır. Girdi üreticisi örnek sırasını ve saat sürekliliğini korumalıdır. Pozitif olay uygulamaya verilirken `take` yalnız bir kez, hemen çağrılır. `src/team19.py` içindeki referans yol karşılaştırma içindir. Orada yüksek frekanslı sağlayıcının bazı istisnaları dışarı çıkabilir ve aynı değişken paketin art arda tekrarı saptanmayabilir. Hızlı yol bu durumlar için [ayrı test](../../tests/test_fast19.py) içerir.

### Tekrar çalıştırma

Takım dizininden NumPy 1.26.4 ve ONNX Runtime kurulu Python ile çalıştırın. [Sabit sürüm](locked.sha256) karar kodunu, [hızlı sürüm](fast/bundle.sha256) birleştirilmiş ONNX grafiklerini doğrular. Kararlar ve gerçek hedefler için kaynak [sayısal kart izi](board/trace.npz), [tablo](board/metrics.json) ve [referans hesabı](board/reference-metrics.json) birlikte verilir. Ana kıyas tek başına, kalan gruplar farklı işlem yükleri altında çalıştı. Bu nedenle farklı gruplardaki gecikmeler hız ölçütüyle sıralanmamalıdır.

```sh
python3 -B -m training.check19
python3 -B -m unittest discover -s tests -p 'test_*19*.py'
bash degerlendir-fast19.sh
python3 -B -m training.rapid19 run/v19-hizli
python3 -B -m training.handoff19 run/v19-kesintisiz
python3 -B -m training.fastduration19 run/v19-uzun
python3 -B -m training.check19 --full
python3 -B -m training.panel19
```

Her tekrar için yeni bir çıktı dizini verin. `degerlendir-fast19.sh` V1.9 CPU girişidir. `degerlendir-v19.sh` aynı yöntemin referans girişidir. Eski teslimi ve bütünlük kayıtlarını korumak için `degerlendir.sh` hâlâ V1.4'ü çağırır. Kartta yeni giriş yalnız ölçüm için ayrılan çalışma kopyasında bu adla çalıştırıldı. Dışarıya yükleme yapılmadı.

Ham modelleri yeniden eğitmek için ayrı çalışma kopyası kullanın. Aşağıdaki işlemler eğitim ağırlıklarını ve doğrulama bilgilerini yazar. Ağ ağırlıklarını eğitmek için PyTorch gerekir. Yüksek frekanslı modelin ham kaynak koşulları [kendi raporunda](hf/README.md) yer alır. ONNX bileşim dosyaları `training.bundle19` ve `training.bundlehf19` modülleriyle oluşturulur. Yeni eğitim mevcut kilitlerle aynı sonuç garantisi vermez.

```sh
python3 -B -m training.features19 run/egitim19
python3 -B -m training.fit19 run/egitim19
python3 -B -m training.calibrate19
```
