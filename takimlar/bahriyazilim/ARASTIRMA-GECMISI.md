# Bahrirota STABIL · Önceki deneyler

[Ana sayfa](README.md) · [O1 üzerindeki ana deney](docs/v14/README.md) · [V2.1 sonuçları](docs/final21/README.md)

Deneyler en yeniden en eskiye sıralıdır. Her bölümdeki sayılar o sürümün veri seti ve karar kurallarıyla elde edildi.

## V2.0 · Ani sakinleşme deneyi

[**Kararları incele**](STABIL-V20.html) · [Yöntem ve sınırlar](docs/v20/README.md) · [Altı karşılaştırma](docs/v20/study/compare.csv) · [Yeni tekne verisi](data/dimda20/manifest.json)

Önceki zamanlayıcı pasif kaydı işaretlerken yeni yol kalan adaylarda sakinleşme arıyor. H2OmniX’te 173 isteğin 19’unda uygun bir an var. V1.10’da 2 doğru, 0 hatalı erken öneri vardı. V2.0 ana deneyinde 5 doğru ve 1 hatalı öneri aldık. Ek eğitimle aynı isteklere 5 doğru, 0 yanlış veren modeller de oldu. Başlangıç zamanı değişince hatalar sürdü. Yeni DIMDA seyrinde her iki sürüm 1.268 istekte 132 doğru ve 2 yanlış öneri verdi.

**V2.0 yerel araştırma sürümüdür.** Kart ölçümleri önceki sürümlere aittir. Yeni geçiş ağı altı eksen gerektiriyor. Üç eksenli ana test bu ağı sınamıyor. Arşivdeki eski yarışma girişi korundu. Yeni sonuçları görmek için takım klasöründe aşağıdaki komutları çalıştırın.

```sh
python3 -B -m training.check_v2
bash degerlendir-v20.sh
```

## Önceki sürümlerin kayıtları

[**V1.10 karar paneli**](STABIL-V110.html) · [Teknik rapor](docs/v110/README.md) · [O1-11 ölçümü](docs/v110/board/v110-durum.json) · [On grup](docs/v110/comparisons.csv) · [Takım ve lisans](README.md#takım-ve-lisans)

## V1.10 · Sakin anı önceden seçmek ve kayıttan doğrulamak

**85 km seyirde 8 doğru öneriden 20’ye çıktık.** Hatalı öneri yoktu. Yalnız blok ortalamaları geldiğinde sistem, tahminin belirsizliğini önceki ölçümlerin gerçekleşen hatasına göre ayarlıyor. [Değişen kararlar](docs/v110/route85.csv)

**H2OmniX’in 173 isteğinde iki doğru erken öneri aldık.** Önceki sürüm bir öneri vermişti. Dokuz adayın en az birinde koşulları karşılayan yalnızca 19 istek vardı. Ek onay için son iki saniyenin jiroskop ve ivme verisini birlikte inceliyoruz. [173 isteği tek tek incele](docs/v110/requests.csv)

Sürekli kayıt yapan bir sensörde **16 istekte** son on örneği ve tam 100 ms’lik hareketi birlikte doğrulayan bir kesit elde ettik. İki erken öneri de bu 16 istek içindeydi. Kayıt seçimi ancak pencere kapandıktan sonra yapılır. Ölçümü önceden başlatması gereken bir cihaz bu yolla tetiklenemez.

O1-11’deki ana değerlendirme 3.286 istekte 2.231 doğru ve 18 hatalı öneri, %14,65 hareket azalması verdi. On grubun toplamında V1.9’a göre **22 ek doğru** öneri var. Toplam 40 hata korundu. Bunlar daha önce incelediğimiz seyirlerin CPU üzerinde yeniden oynatılmasıyla elde edildi. Fiziksel IMU kimlik kontrolünden geçmedi. Farklı başlangıç anlarında hatalar sürdü. [Zaman kaydırma sınaması](docs/v110/shifts/summary.json) · [Aynı akışta iki yöntem](docs/v110/board/joint/summary.json)

```sh
python3 -B -m training.check110
bash degerlendir-v110.sh
```

V1.10’u çalıştırmak için yukarıdaki sürüme özel betiği kullanın. Önceki teslimin bütünlüğünü korumak için eski `degerlendir.sh` girişini değiştirmedik.

## Önceki sürümlerin sonuçları

[**V1.9 karar panelini aç**](STABIL-V19.html) · [Teknik rapor](docs/v19/README.md) · [Kart ölçümü](docs/v19/board/v19-durum.json) · [Beş geliştirmeyi karşılaştır](docs/v19/ablation/README.md) · [Önceki sürüm](docs/v18/README.md) · [Takım ve lisans](README.md#takım-ve-lisans)

## V1.9 · Kısa sakinlikleri fark etmek

**O1-11’in CPU’sunda 3.286 istekte 2.231 doğru, 18 hatalı öneri.** V1.8’in 2.204 doğru ve 27 hatalı önerisiyle aynı hedefler üzerinden karşılaştırıldı. İki sürüm de ilk adaya göre hareketi %14,65 azalttı. Yeni yöntem ölçüme onay verme konusunda daha seçici. Ana koşuda son karar adımı beş doğru öneride 20 ms’lik uygulama sınırını aştı. Bu yüzden kayıt üzerindeki isabet sayısı canlı teslim sayısı olarak yorumlanmamalı.

**H2OmniX 01–05** için 173 isteğin sadece 19’unda zamanında erişilebilen bir sakinlik vardı. V1.8 hiçbir isteğe onay vermemişti. V1.9 bir doğru öneri verdi ve hiç yanlış öneri vermedi. Kart tek başına kayıtları işlerken bu öneri hedef başlamadan yaklaşık 119 ms önce uygulamaya ulaştı. [Farklı başlangıçlarla tekrar](docs/v19/hf/README.md) iki hatalı öneri de ortaya çıkardı. Bu küçük örnek farklı teknelere uyumun henüz sınırlı olduğunu gösteriyor.

**CANOE’de** dört kesitte 486 isabet ve 13 hata, 533 isabet ve 7 hataya döndü. 85 km’lik seyirde ise 18 isabetten 8’e düşüldü. [On grubun tamamı](docs/v19/comparisons.csv) önceki çalışmalarda görülen kayıtları kullanıyor. Karışımın tek başına daha iyi olduğu gösterilemedi. En net katkı aynı hareketleri 100 Hz jiroskop örnekleriyle işlemekten geldi.

İki sinir ağı ve bir sönümlü salınım modelinin tahminleri ağırlıklı birleştirilir. Ayrı bir ağ hatayı ve hareket sınırını aşma riskini tahmin eder. Geçmiş gerçek ölçümler belirsizlik payını günceller. Ham jiroskop bulunuyorsa ek olarak dört ağ son 80 örneği inceler. [Aynı hedefte onay kuralı](src/team19.py) tek tekneye veya kayıt adına göre değişmez.

**Kart deneyi** kayıtlı gerçek jiroskop verileriyle yapıldı. Fiziksel sensör kimlik kontrolünden geçmedi. Yeni canlı ölçüm veya V1.9 videosu sunulmuyor. Eski demo ve yarışma girişi önceki sürüme aittir. V1.9’un yerel CPU ölçümü için takım klasöründe aşağıdaki komutları çalıştırın.

```sh
python3 -B -m training.check19
bash degerlendir-fast19.sh
```

## V1.8 · Hareket değiştiğinde hangi modeli seçmeli?

V1.8 her ölçüm isteğinin başında üç yöntemin geçmiş performansını karşılaştırıyor. Önce benzer hareket koşullarını arıyor. Yeterli veri yoksa V1.7 ile devam ediyor. Model seçimi için tekne adı, GPS ya da ileride ölçülecek değerler kullanılmıyor. İlk seçim değiştirilmeden diğer yöntemler de aynı akışı izliyor. Üç hedefin gerçek hareketi de gözlenince sistem sonraki istek için öğreniyor.

| Kayıt | Hareket azalması V1.7 → V1.8 | Zamanında doğru | Yanlış |
|---|---:|---:|---:|
| Ana kıyas, 3.286 istek | %14,64 → %14,65 | 2.210 → 2.204 | 27 → 27 |
| 85 km’lik seyir, 1.910 istek | %6,31 → %10,46 | 17 → 18 | 1 → 1 |
| [Valkyrie VI](docs/v18/novel/README.md), 1.106 istek | %2,10 → %2,93 | 44 → 44 | 3 → 2 |
| CANOE, bilinen 1.032 istek | %13,68 → %13,68 | 486 → 486 | 13 → 13 |
| CANOE, sonraki 561 istek | %11,21 → %11,21 | 44 → 44 | 5 → 5 |
| H2OmniX 01–05, 173 istek | %14,27 → %14,82 | 0 → 0 | 0 → 0 |

**Kararımız** V1.8’i ayrı bir aday olarak korumak. 85 km’lik seyirde ve yeni teknede V1.7’ye göre daha sakin anlar bulduk. Ana kıyasta altı isabet kaybı, H2OmniX 01–05’te hiç erken öneri gelmemesi ve üç yöntemin birlikte çalıştırılmasının maliyeti önemli. Otomatik seçim her seyirde en iyi sabit yöntemi geçmedi.

Takım klasöründe `bash degerlendir-v18.sh` V1.8’i, `python3 -B -m training.check18 --full` on kayıt grubunun tam tekrarını çalıştırır. [Kart sonuçları](docs/v18/board/metrics.json) gerçek seyir kayıtlarının O1-11 CPU’sunda yeniden işlenmesine dayanır. V1.8 ile canlı kart sensöründen veri doğrulanamadı. Yarışma girişi `degerlendir.sh` V1.4’ü koruyor. Aşağıdaki bölümler ve eski demo bağlantısı önceki sürümlere ait.

## V1.7 araştırma sonucu

Yeni sürüm üç GRU ile ölçüm zamanı seçiyor ve önceki seçimlerin gerçekleşen hatalarıyla tekneye uyum sağlıyor. O1-11 üzerinde 11.390 isteği üç sürümle çalıştırdık. Harekette 1,50 °/s ve ek beklemede 900 ms sınırlarını koruduk.

| Kayıt | Zamanında doğru V1.6 → V1.7 | Sınır üstü öneri | Hareket azalması |
|---|---:|---:|---:|
| Ana kıyas, 3.286 istek | 1.659 → 2.210 | 45 → 27 | %11,06 → %14,64 |
| CANOE, bilinen 1.032 istek | 404 → 486 | 24 → 13 | %8,51 → %13,68 |
| CANOE, ayrılan 561 yeni istek | 67 → 44 | 23 → 5 | %6,93 → %11,21 |
| H2OmniX 01–05, 173 istek | 0 → 0 | 0 → 0 | %9,08 → %14,27 |

**Sürüm kararı.** Yeni CANOE kesitlerinde hatalar azalırken daha fazla çekimser kaldık. Ana kıyasta ortalama ek bekleme 255 ms’den 377 ms’ye çıktı. H2OmniX 01–05’te erken öneri koşulu karşılanmadı. [Kısa hazırlıklı teyit](docs/v17/confirm/README.md) bir sakin hedefi doğruladı ancak fazladan sekiz gözlem gerektirdi. Bu sonucu erken öneri olarak saymıyoruz. [O1-11 ölçümü](docs/v17/board/v17-durum.json) CPU ve kayıtlı hareket verileriyle alındı. Canlı sensör kimliği doğrulanamadı. [Dayanıklılık deneyi](docs/v17/board/duration.json) önceki O1-14 sensör kaydının hızlandırılmış tekrarıdır.

Yarışmanın `degerlendir.sh` betiği V1.4’ü çalıştırmaya devam eder. V1.7’yi bu klasörde `bash degerlendir-v17.sh` ile ayrı değerlendirin. `python3 -B -m training.check17 --full` 34.170 kararı yeniden hesaplar ve kart kaydıyla karşılaştırır. [Karar paneli](STABIL-V17.html) çevrimdışı açılır. [Dokuz grup, karşı testler ve sınırlar](docs/v17/README.md) birlikte okunmalıdır. Aşağıdaki V1.6 verileri önceki sürüme aittir.

## V1.6 araştırma sonucu

Yarışmadaki **V1.4 GRU** ve yeni **V1.6 adayı** aynı O1-14 üzerinde, yarışmanın ölçüm betiğiyle ayrı klasörlerde çalıştırıldı. Her iki yol da CPU kullandı. Ana testte belirgin bir kazanım var. İki önceden tanımlı koşul sağlanmadığı için `degerlendir.sh` V1.4’ü çalıştırmaya devam ediyor. Yeni aday `degerlendir-v16.sh` ile ayrı çalışır.

| Ana test · 3.286 istek | V1.4 | V1.6 |
|---|---:|---:|
| İlk fırsata göre hareket azalması | %9,72 | **%11,06** |
| Zamanında ve sınır içinde öneri | 1.550 | **1.659** |
| Hareket sınırını aşan öneri | 50 | **45** |
| Bekleme sınırını aşan öneri | 75 | **0** |
| Ortalama ek bekleme | 278 ms | **255 ms** |
| Ortalama işlem süresi | **12,08 ms** | 15,16 ms |
| İşlem süresi p95 | **31,26 ms** | 38,26 ms |

**Yarışma yolunu neden koruduk?** Yeni 1.032 CANOE görevinde zamanında doğru öneriler 333’ten 404’e yükselirken sınır üstü öneriler 18’den 24’e çıktı. H2OmniX 01–05’te 20 fırsatın 10’unda uygun anı seçtik, ancak bu anları ölçümden önce güvenle öneremedik. İki sürümün de bu gruptaki erken öneri sayısı sıfır. [Önceden belirlenen koşullar](docs/v16/plan.md) ve [karar kaydı](docs/v16/decision.json) birlikte incelenebilir.

**Deney kapsamı.** Yedi kayıt grubunda 7.977 istek, sürüm başına bir seçim. Yerel CPU ve O1-14 aynı 15.954 seçim ve öneri durumunu üretti. Ekip dışındaki bir teknenin 85 km’lik tek kaydında V1.4 hareketi %12,67, aday %7,96 azalttı. Kayıtlı seyir, sabit karttaki canlı IMU ve fiziksel tekne deneyi ayrı kanıt düzeyleridir. Bu sürümde hareketli tekne üzerinde canlı deneme yapılmadı.

[O1-14 · V1.4](docs/v16/board/pr15-durum.json) · [O1-14 · V1.6](docs/v16/board/v16-durum.json) · [Tüm gruplar](docs/v16/groups.csv) · [Kalibrasyon](docs/v16/predictability/README.md) · [Ölçüm kalitesi](docs/v16/benefit/README.md) · [Süre ve veri kaybı denetimleri](docs/v16/guard/README.md) · [TIDL](docs/v16/ti/README.md)

[STABIL-V16.html](STABIL-V16.html) dosyasını indirip açınca her kayıt grubunda V1.4 ve V1.6’nın aynı istekte seçtiği anları görebilirsiniz. **Göster** filtresinde “Yalnız V1.4 zamanında doğru” veya “V1.6 sınır üstü öneri” seçimleriyle başarısız örnekleri inceleyebilirsiniz. Ekran yerelde çalışır.

### Hangi işi hangi işlemci yapmalı?

- **Canlı karar için CPU.** Yardımcı CNN’de her olası seçimi CPU’ya kontrol ettirerek 6.401 isteğin tam kararını koruduk. Süre iki koşuda %31,6 ve %33,3 arttı. Ana GRU hızlandırıcıya taşınmış sayılmaz. [Ardışık karar deneyi](docs/v16/ti/seri/README.md)
- **Hazır geçmişlerin toplu taraması için TIDL16.** 3.286 başlangıç geçmişinde 96’lı gruplar ve 35 eşitlikte CPU kontrolüyle en düşük puanlı adayın konumu her girdide eşleşti. En hızlı doğrudan CPU ölçümünün ortancası 922,76 ms, kontrollü TIDL16 161,31 ms. Bu **5,72 kat** fark yalnızca aynı hazır arşivin puanlanmasında ölçüldü. [Arşiv deneyi](docs/v16/ti/arsiv/README.md)
- **Sabit sensör kararlılığı.** 90 dakikada 539.994 okuma, 6 kaçan aralık, 0 sıfırlama, en yüksek 40,61 °C. Dört tekne kaydını birlikte oynatırken ayrıca 1.032 isteğin 1.031’i önceki seçimle eşleşti. Bir çekimser karar süre korumasıyla iptal edildi. [Canlı ölçüm](docs/v16/health/README.md) · [Kayıtlı yük deneyi](docs/v16/pace/README.md)

### V1.6’yı tekrar çalıştırın

Takım klasöründe, [aşağıdaki Python ortamını](README.md#kurulum-ve-çalıştırma) kullanın. O1’de kurulu TI ONNX Runtime ortamını koruyun.

```sh
python3 -B -m training.check16
python3 -B -m unittest discover -s tests
bash degerlendir-v16.sh
python3 -B -m training.check16 --full
```

Yayımlanmış video V1.0’a ait. Yeni iki kayıt yerel dosyalardır. [O1-14 çekiminin yöntemi ve kapsamı](docs/v16/demo.md) ayrı açıklanmıştır.

### V1.5 model karşılaştırması


[Dokuz modelin karşılaştırması](docs/v15/README.md) · [Etkileşimli panel](STABIL-V15.html) · [Veri tablosu](docs/v15/groups.csv)

GRU-96, CNN-2× ve CNN-4× için ikişer, dörder ve sekizer saniyelik geçmişlerle dokuz model eğittik. 4 saniyelik GRU ana karşılaştırmada en fazla hareket azalmasını sağladı. V1.4’te doğru ve zamanında öneri sayısı daha yüksek kaldı. Yarışma komutu V1.4’teki yolu kullanıyor. V1.5’i ONNX ile sınamak için takım klasöründe `python3 -B -m training.check15` çalıştırın. Yerel sonuçlar aşağıdaki eski kart çalışmasından ayrı tutuldu.

## V1.3 ve önceki çalışmalar

<details>
<summary>Önceki sürümün kart testleri ve 11 seyirlik Doppler karşılaştırması</summary>

### V1.3 · Önceki sürümün kontrolleri

| Soru | Sonuç |
|---|---|
| Kart yetişiyor mu? | O1-14’te 180 saniye, 1.780 blok, 36 karar. Son SPI okumasının başlangıcından karara p95 **7,21 ms**. On örneğin toplanması dahil p95 **97,19 ms**. Aşım yok. Kart sabit. |
| Farklı teknede ne oldu? | 173 isteğin **152**’sinde uygun an yoktu. **17**’sinde GRU o anı kaçırdı. **4**’ünde doğru anı seçti ama ham tahmin yüksek kaldı. Ana yöntem hiç öneri vermedi. Daha erken onay deneyleri yanlışları artırdı. |
| Hızlandırıcıyı neden seçmedik? | Ayrı Doppler arşiv ağında TIDL16, 182 seçimin hepsini korudu. Ön işleme ve seçimle p95 CPU’da 3,44 ms, TIDL16’da 4,76 ms. TIDL8’in 32 seçimi değişti. [Donanım kanıtı](docs/denetim13/board.json) |

**Doppler araştırması** · 11 seyirde 629 kayıt için eşik seçimini dış seyirden ayırdık. Seçici ağ, en düşük hız kuralının 72 kararına müdahale etti. 63 seçim iyileşti, 9 seçim kötüleşti. Tüm isteklerde hata %7,12 azaldı. Aynı teknenin daha önce incelenmiş kayıtlarında yapıldı. Ayrı sabit ağın 12–13 karşılaştırmasında en düşük hızla 99/182 seçim aynıydı. Aykırı hızları eleyen basit kural, ortalama hatada sabit ağı geçti. [Deney, karşılaştırmalar ve sınırlar](docs/denetim13/README.md)

Takım klasöründe çevrimdışı denetim için aşağıdaki komutu kullanın. Tekrar eğitim gerekmez.

```bash
python3 -B -m training.check13
```

[Ayrıntılı V1.3 raporu](docs/denetim13/README.md)

</details>

<details>
<summary>İptal edilebilir hazırlık, 3B dijital ikiz ve arşiv deneyleri</summary>

### V1.2 · Tekneye özgü kalibrasyon

[**Karar panelini aç**](STABIL-V12.html) · [Yöntem ve tüm karşılaştırmalar](docs/deney12.md) · [Deney planı](docs/plan12.md)

H2OmniX'in daha önce incelenen 173 isteğinde ana GRU hiç öneri vermedi. İptal edilebilir hazırlık kullanan isteğe bağlı ek yöntem **4 koşullu adaydan 3'ünü korudu**. Üçü de hedef ölçümde 1,50 °/s altında kaldı. Uygun an bulunan 21 isteğin 18'i kaçtı. Aynı son kontrolle basit eşik de 19 adaydan 3'ünü korudu. Ayar seçiminden ayrılan 182 istekte toplam öneri 76'dan 82'ye çıktı. Hatalı öneri sayısı üçte kaldı. İstek zamanı kaydırılınca bir ek hatalı öneri görüldü.

O1-14 üzerinde normal başlangıçta 814 görev yerel sonuçlarla eşleşti. Beş başlangıcın toplamında basit eşik 731 hazırlıktan 111 ek öneri, uyarlamalı yöntem 176 hazırlıktan 62 ek öneri verdi. Her ikisinde birer ek hata görüldü. Ek kontrol hazırlık bloğunun sonuna kadar sürdüğü için tek aşamalı erken tetikleme gereken görevlerde ana GRU geçerlidir. Yarışma betiği ve ana ölçüt değişmedi. Tek komutla yeniden deneyin.

```bash
python3 -B -m training.check12 --full
```

### Üç boyutlu İDA gösterimi

[Tek dosyalık dijital ikizi indirip tarayıcıda açın](web/ikiz/build/STABIL-3D.html) · [Kontroller, veri kapsamı ve canlı bağlantı](web/ikiz/README.md)

Seyir 12 açıldığında **GRU · Neden?** düğmesi ilk ölçüm fırsatını ve seçilen andaki hareketi karşılaştırır. Önceki karara giderek beklemenin hareketi artırdığı örneği de görebilirsiniz. **Doppler seçimi** ayrı bir modelin paket tercihlerini gösterir. Bu ekran kayıt modunda üç gerçek tekne seyri ile bir sabit O1-05 kaydını oynatır. Gövde ve çevre temsilidir. Yönelim bağıl bir kestirimdir. Canlı kip ayrı bir kart bağlantısı gerektirir. Bu sürümde canlı bağlantı yalnızca yerel sinyal ve arşiv şemasıyla sınanmıştır.

**Dalga simülasyonu** ayrı bir inceleme ekranıdır. Tarayıcıda Simülasyon düğmesinden açılır. 24 noktada kaldırma kuvveti hesaplanarak düşey hareket, yalpa ve yunuslama gösterilir. Kütle ve boyutlar varsayımdır. Simülasyon çıktıları sensör, eğitim, değerlendirme ya da canlı demo verisi olarak kullanılmaz. Bu isteğe bağlı ekran yarışma betiği tarafından çalıştırılmaz. Çıkarımın tamamı O1 üzerinde yürütülür ve tarayıcı gerektirmez. [Three.js lisansı MIT](web/ikiz/THREE-LICENSE.txt) ve [DMIAN lisansı Apache 2.0](web/ikiz/DMIAN-APACHE.txt) kapsamında kullanılmıştır. [Model, birimler ve sınırlamalar](web/ikiz/README.md#dalga-simülasyonu) açıklanmıştır.

### Sonuçları yeniden üretin

Takım klasöründe NumPy ve ONNX Runtime kurulu Python ile çevrimdışı kontrolü başlatın.

```bash
python3 -B -m training.jury11
```

[11 seyir, 629 karşılaştırma ve 2.172 yapay hata deneyi](docs/juri/README.md) · [Sonuç tabloları](docs/juri/oof11.json)

Her seferinde bir seyri dışarıda bırakarak eğittiğimiz ağlar, en düşük hızı seçen kurala göre sekiz seyirde daha düşük, üçünde daha yüksek hata verdi. Tüm ortak isteklerde ortalama hata %9,42 azaldı. Bu geriye dönük çapraz kontrol ayrı eğitilmiş modeller kullanır. Aşağıdaki V1.1 deneyi tek bir sabit modele aittir.

### V1.1 · Sürekli kayıt yapan araçlar için iki ek seçenek

**Hangi hız kaydını saklamalıyız?** H2OmniX teknesinin eğitimden ayrılan iki seyrinde 816 gerçek Doppler paketi içeren 182 isteği karşılaştırdık. Yeni modelin seçtiği kayıtlarda referans hıza göre ortalama hata ilk pakete göre **%29,88 azaldı**. En düşük hız kuralına kıyasla fark %1,26 ve istatistiksel belirsizlik sürüyor. Karar için 900 ms veri birikir. İkinci seçenek, tamamlanmış IMU bloklarını 1,5 °/s sınırına göre denetler. Bu sabit ağ sonradan O1-14 üzerinde de denendi.

[**182 kararı tek tek incele**](STABIL-V11.html) · [Deney ve yeniden üretim](docs/deney11.md) · [Sabitlenen plan](docs/plan11.md)

</details>
