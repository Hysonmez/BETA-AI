# ADR-0030: Dinlenmede sensörler arası tutarlılık (ön kayıt)

- Durum: Kabul; sonuç **olumsuz** (K1 geçti, K2'nin tespit kısmı 40/40 geçti, K2'nin "üç IMU" kapsama koşulu
  sağlanmadı: `NO_FAULT4` IMU 1'de hiç dinlenme penceresi yok). İzleyici isteğe bağlı ve varsayılan kapalı kalır.
  Ön kayıt commit'i `fae907c` (2026-12-15). Kural, eşikler ve veri kümeleri **değerlendirme koşusundan önce** yazıldı ve commit
  edildi. "Karar" bölümü sonuçlar görüldükten sonra değiştirilmez; sapma olursa "Sonuç" bölümündeki
  "Plandan sapmalar"da gerekçesiyle yazılır.
- İlgili: `src/tiny_aero/health.py` (`HealthTracker` jiroskop bias/kayma izleyicisi; bu ADR onu değiştirmez),
  `src/tiny_aero/preprocessing.py` (`is_idle`, `validate_window`), ADR-0013 (simülasyon/enjeksiyon etiketleme kuralı).
- Sonuç dosyaları (kart dışı): `benchmarks/dogrulama_2026-12-16/tutarlilik/`. Kart (isteğe bağlı, sonra):
  `benchmarks/o1_<tarih>/tutarlilik/`.

## Bağlam

Mevcut sensör sağlığı katmanı (`HealthTracker`) dinlenme pencerelerinde yalnızca jiroskop bias'ını ve kaymasını izler.
İvmeölçer ile jiroskobun **birbirini doğrulayıp doğrulamadığına** bakan bir denetim yok:

- `health.py` / `monitor.py` içinde yerçekimi normu ya da ivme ↔ jiroskop tutarlılık denetimi **yok** (doğrulandı).
- Kalıp sıcaklığı (`temp_c`) sürücüde okunuyor (`sensors/icm20948_spi.py`, `sensors/chain.py`) ve her örneğin
  `meta` alanına konuyor; `runtime.run_stream` ve `Monitor` onu hiç okumuyor (doğrulandı).

Bu ADR, sınıflandırıcıya, olay durum makinesine, sağlık indeksine ve alarmlara dokunmadan, yalnızca **dinlenme**
pencerelerinde çalışan, isteğe bağlı bir tutarlılık izleyicisi ekler ve önceden yazılmış bir kuralla değerlendirir.

## Ön kayıttan önce görülenler (dürüstlük notu)

Tasarım sırasında şu veriler görüldü; bunların hiçbiri izleyici çalıştırılarak elde edilmedi:

- `benchmarks/o1_2026-12-11/kayit/dinlenme_01.csv` (60 s, 375 Hz, sıcaklık sütunu yok) özet istatistikleri:
  ortalama ivme normu 9,706 m/s² (≈ 0,990 g), örnek başına std ivme ≈ 0,012 m/s², jiroskop ≈ 0,0016 rad/s,
  jiroskop değerleri 1 LSB = 0,001064 rad/s (±2000 °/s ölçeğinde 16 bit) adımlı.
- `rest_dlpf.jsonl.gz` dosyasının ilk iki `health` kaydı (jiroskop bias normu ≈ 0,34 °/s).
- Kayıt dosyalarındaki kayıt türleri: kart JSONL günlüklerinde **ham örnek yok**, yalnızca ~1 Hz `health`
  anlık görüntüleri (jiroskop bias EWMA'sı dâhil, ivme ortalaması ve sıcaklık yok).
- `NO_FAULT4.mat` dosyasının yapısı: IMU sütunları (`T` sıcaklık sütunu dâhil), ~380 Hz, ~104 s kayıt.
  Doğrulama verisinde norm, eğim, bias ya da sıcaklık değeri **hesaplanmadı**.

## Karar: izleyici (`ConsistencyMonitor`, `src/tiny_aero/health.py`)

Yalnızca geçerli **ve** kural tabanlı dinlenme kapısının (`is_idle`, `model/manifest.json` `idle_gate`) dinlenme
dediği pencerelerde çalışır (128 örnek, adım 32, çalışma zamanıyla aynı). Pencere başına `a` = ortalama ivme vektörü,
`ω` = ortalama jiroskop vektörü.

- **Taban**: ilk `3,0 s` dinlenme süresinin ortalama normu `n0` ve jiroskop ortalaması `b0` (sıfır hız ofseti).
- **Dinlenme aralığı**: aralarında `1,0 s`'den büyük boşluk olmayan ardışık dinlenme pencereleri. Her yeni aralıkta
  eğim referansı (`u0` = aralık başındaki yerçekimi yönü) ve jiroskop integrali sıfırlanır.
- (a) **yerçekimi normu** → `yercekimi_normu`: `| |a|/g0 − 1 | > 0,03` (g0 = 9,80665) **veya** taban öğrenildikten
  sonra `| |a|/n0 − 1 | > 0,02`.
- (b) **ivme ↔ jiroskop** (aralık içinde): `eğim` = `a` yönü ile `u0` arasındaki açı; `dönüş` = `∫(ω − b0)dt`
  vektörünün `u0`'a dik bileşeninin büyüklüğü (yalnızca o bileşen yerçekimi yönünü döndürebilir).
  - `eğim > 2,0° + dönüş` → `ivme_tutarsiz` (dönüş olmadan eğim).
  - `|ω − b0| > 0,5 °/s` **ve** `eğim < 2,0°` → `jiroskop_tutarsiz` (eğim olmadan dönüş). Varsayım: makine gerçekten
    duruyor; dinlenme kapısı yalnızca AC enerjisine bakar, yavaş sabit bir sapma (yaw) dönüşü de bayrak üretir.
- (d) **takılı eksen** → `eksen_takili`: bir kanal pencere boyunca birebir sabit (tepe-tepe = 0) iken aynı
  sensörün (ivme ya da jiroskop) başka bir kanalı sabit değil. (Bütün sensör donarsa doğrulayıcı zaten
  `frozen_*` ile pencereyi geçersiz sayar.)
- **Kalıcılık**: bayrak 2 ardışık dinlenme penceresinde koşul sağlanınca açılır, 3 ardışık temiz pencerede kapanır.
- (c) **bias ↔ sıcaklık** (yalnızca bilgi, **bayrak değil**): `ω − b0`'ın EWMA'sı (τ = 2 s). Normu ≤ 0,2 °/s ise
  `kararli`; sıcaklık yoksa `sicaklik_yok`; sıcaklık aralığı < 1,0 °C iken bias değiştiyse `aciklanamayan`; aksi
  hâlde en çok değişen eksenin bias'ı ile sıcaklık arasındaki Pearson |r| ≥ 0,7 ise `sicaklik_iliskili`, değilse
  `aciklanamayan` (geçmiş: saniyede en çok 1 nokta, en çok 600 nokta).

### Eşiklerin gerekçesi (değerlendirme verisine bakılmadan)

- Norm ±%3: Dünya yüzeyinde yerçekimi ≈ 9,78–9,83 m/s² arasında değişir (±%0,3); fabrika ayarlı, kullanıcı
  kalibrasyonu yapılmamış bir MEMS ivmeölçerin ölçek ve sıfır-g hataları yüzde mertebesindedir (bu ADR'de veri
  sayfası sayısı ayrıca doğrulanmadı). Pencere ortalamasının gürültüsü ise örnek std'sinin √128'de biri
  (≈ 0,001 m/s² ≈ %0,01) olduğundan eşiği belirleyen gürültü değil, sabit kalibrasyon hatasıdır. %3, enjekte edilen
  %5 ölçek hatasının altında kalır.
- Taban göreli ±%2: aynı cihazın kendi tabanına göre sabit kalibrasyon hatası düşer; geriye sıcaklıkla kayma ve
  gürültü kalır. %2, %5 enjeksiyonun yarısından küçük ve pencere gürültüsünün çok üstündedir.
- Jiroskop 0,5 °/s: enjekte edilen 1 °/s basamağın yarısı; pencere ortalamasının gürültüsü (≈ 0,09 °/s / √128 ≈
  0,01 °/s) ve 1 LSB (0,061 °/s) bunun çok altındadır. Eşik, tabandan sonra 0,5 °/s'ye kadar (ör. sıcaklıkla) bias
  kaymasına izin verir; `HealthTracker`'ın taban eşiği (1 °/s) bundan gevşektir.
- Eğim 2°: pencere başına yön gürültüsü ≈ 0,001 rad'dan (≈ 0,006°) çok büyük; 2° sıfır-g ofsetinin g'ye göre
  ≈ %3,5'lik değişimine karşılık gelir.
- Taban 3 s: ≈ 35 pencere; pencere ortalamaları zaten düşük gürültülü olduğundan kısa taban yeterlidir ve kısa yer
  aralıklarında (doğrulama uçuşlarının kalkış öncesi kısmı) da kullanılabilir.

### Çalışma zamanına bağlama (isteğe bağlı, ek çıktı)

- `Monitor(consistency=True | ConsistencyConfig)` ya da canlı/servis giriş yollarında (`alarm_from_env=True`)
  `$TINY_AERO_CONSISTENCY=1`. **Varsayılan: kapalı.** Analiz betikleri ortam değişkeninden etkilenmez.
- Açıkken: `health` anlık görüntüsüne `consistency` bloğu ve bayrak değişiminde `health_event` kaydı
  (`category: "consistency"`) eklenir. `runtime.run_stream` son `temp_c` değerini örnek `meta`'sından alır (yalnızca
  izleyici açıkken). Sınıflandırıcı, FSM, sağlık indeksi, alarm kuralları ve resmî değerlendirme çıktısı değişmez.
  `cli.py` değişmez.
- Panoya (`dashboard/static/index.html`) "Dinlenmede sensör tutarlılığı" kartı eklenir; izleyici kapalıyken "kapalı"
  yazar.

## Veri kümeleri

- **B1 (kart, ham)**: `benchmarks/o1_2026-12-11/kayit/dinlenme_01.csv` — kartta, masada hareketsiz, 60 s,
  375 Hz; sıcaklık yok, bu yüzden (c) burada `sicaklik_yok`/`kararli` olur.
- **B2 (kart, vekil)**: dinlenme JSONL günlükleri `o1_2026-12-15/sensor_chain/rest_{dlpf,ardupilot-1125,
  ardupilot-375}.jsonl.gz`, `o1_2026-12-14/dayaniklilik_fifo/live_fifo.jsonl.gz`,
  `o1_2026-12-11/dayaniklilik_15dk/live_tidl_15dk.jsonl.gz`. Ham örnek olmadığından yalnızca (b)'nin jiroskop
  tarafının **vekili** hesaplanabilir: `health` kayıtlarındaki jiroskop bias EWMA'sının (τ = 5 s), 3 s dinlenme
  görüldükten sonraki ilk değere göre değişimi > 0,5 °/s, 2 ardışık kayıt. Norm, eğim, takılı eksen ve sıcaklık
  bu günlüklerden hesaplanamaz. **Bilgi amaçlı, karara girmez.**
- **V1 (doğrulama, birincil)**: UAV-FD `NO_FAULT4` (doğrulama bölmesinin tek arızasız uçuşu), **kaydın tamamı**
  (yer + hava), IMU 0, 1, 2 ayrı ayrı, `T` sıcaklık sütunu ile, sürekli parçalar 375 Hz'e yeniden örneklenir
  (`resample_uniform`, 50 ms'den büyük boşlukta parça ayrılır). Dinlenme pencerelerini dağıtılmış kapı seçer.
- **V2 (doğrulama, ikincil)**: `FAULT_M3_5`, `FAULT_M3_10` (doğrulama bölmesi; pervane arızası, dinlenmede sensör
  sağlamdır), aynı işlem. **Bilgi amaçlı, karara girmez.**
- **Test bölmesi (`NO_FAULT5/6`, `FAULT_M4_*`, `test.npz`, `test-seti/`) hiçbir adımda okunmaz.**

### Enjeksiyon (yalnızca V1)

Temiz V1 koşusundan, her IMU için dinlenme aralıkları (ardışık dinlenme pencereleri) çıkarılır. Her aralıkta
enjeksiyon noktası: `max(aralığın ilk penceresinin bitişi, tabanın hazır olduğu an) + 0,5 s`'den sonra biten ilk
pencerenin ilk örneği. Hata o örnekten parçanın sonuna kadar sürer (sensör arızası kendiliğinden geçmez). Her
nokta için 10 ayrı koşu:

- `scale`: üç ivme ekseni ×1,05 (ölçek hatası +%5) → beklenen `yercekimi_normu`
- `gyro_x|y|z`: tek eksene +1 °/s basamak → beklenen `jiroskop_tutarsiz`
- `stuck_<kanal>`: 6 kanalın her biri enjeksiyon anındaki değerinde sabit → beklenen `eksen_takili`

**Tespit**: enjeksiyon örneğinden sonra başlayan (tümüyle hatalı) ve temiz aralığın bitişini aşmayan dinlenme
pencerelerinden **3.'süne kadar** beklenen bayrağın açık olması. Bu tür en az 3 dinlenme penceresi yoksa deneme
"değerlendirilemez" sayılır ve ayrıca raporlanır.

## Kural (ön kayıt)

- **K1 (yanlış bayrak)**: B1'de ve V1'in üç IMU'sunun tamamında **sıfır** bayrak açılışı (dört bayrağın hiçbiri).
- **K2 (tespit)**: değerlendirilebilen tüm enjeksiyon denemelerinde (her tür için) beklenen bayrak 3 dinlenme
  penceresi içinde açılır (%100) **ve** her tür V1'in üç IMU'sunun her birinde en az bir değerlendirilebilir denemeye
  sahiptir.
- **Sonuç**: K1 ve K2 sağlanırsa "olumlu", aksi hâlde "olumsuz". Sonuç ne olursa olsun yazılır.
- **Olumlu olsa bile** izleyici varsayılan olarak **kapalı kalır** (kartta sıcaklıklı ham dinlenme kaydıyla
  doğrulanmadı; varsayılanı açmak ayrı bir ADR ister).
- **Bilgi (karara girmez)**: B2 vekili, V2 yanlış bayrakları, jiroskop basamaklarında aralık sonundaki (c) etiketi
  (beklenti `aciklanamayan`), pencere başına CPU maliyeti (bu makinede ve ARM64 kapsayıcısında).

Değerlendirme: `python -m training.consistency_eval --out benchmarks/dogrulama_2026-12-16/tutarlilik`
(betik bu ADR ile aynı commit'te).

## Kart

Commit'li kart günlüklerinde kalıp sıcaklığıyla birlikte ham dinlenme örneği yok (B1'de sıcaklık yok, B2'de ham
örnek yok). Bu yüzden kartta (c) dâhil tam denetim için `scripts/board_consistency_check.sh` (≤ 10 dk, kart
hareketsiz, enjeksiyon yok) eklenir: izleyici açık canlı koşu + sıcaklıklı ham kayıt, çıktı
`benchmarks/o1_<tarih>/tutarlilik/`. `--dry-run` simüle IMU kullanır ve çıktısını açıkça **SİMÜLASYON** olarak
etiketler. Kart koşusu bu ADR'nin kararına girmez (kart şu an erişilebilir değil).

## Sonuç

Ayrıntı ve dosyalar: `benchmarks/dogrulama_2026-12-16/tutarlilik/README.md`. Değerlendirme ön kayıt commit'inden
(`fae907c`) sonra, betik değiştirilmeden bir kez çalıştırıldı.

| Denetim | Sonuç |
|---|---|
| K1 — B1 kart ham dinlenme (700 dinlenme penceresi) | **0 bayrak** (norm 0,988–0,992 g, eğim ≤ 0,074°, jiroskop artığı ≤ 0,053 °/s) |
| K1 — V1 `NO_FAULT4` IMU 0 / IMU 2 (211 / 211 dinlenme penceresi) | **0 bayrak** |
| K1 — V1 `NO_FAULT4` IMU 1 | 0 dinlenme penceresi → ölçülemedi (kural "üç IMU'nun tamamında sıfır" diyor; sıfır pencerede sıfır bayrak boş bir geçiştir) |
| K2 — tespit (değerlendirilebilen tüm denemeler) | **40/40**: ölçek +%5 4/4, jiroskop +1 °/s 12/12, takılı kanal 24/24; jiroskop 1., diğerleri 2. dinlenme penceresinde |
| K2 — her tür üç IMU'da | **sağlanmadı**: yalnız IMU 0 ve IMU 2 |
| Bilgi — B2 kart JSONL vekili (5 günlük) | 0 açılış; bias değişimi en çok 0,129 °/s |
| Bilgi — V2 `FAULT_M3_5/_10` | IMU 0/2'de 0 bayrak; IMU 1'de dinlenme penceresi yok |
| Bilgi — (c) jiroskop basamaklarında aralık sonu etiketi | 12/12 `aciklanamayan` (beklenen) |
| Bilgi — CPU, dinlenme penceresi başına | Mac ort. 84 µs; ARM64 kapsayıcısı ort. 75 µs, p99 139 µs (≈ %0,1 çekirdek; kartta ölçülmedi) |

**Karar: olumsuz.** Ön kayıtlı kural K1 ve K2'nin birlikte, K2'nin de üç IMU kapsamasıyla sağlanmasını istiyordu;
IMU 1 hiç dinlenme penceresi vermediği için kural sağlanmadı. Bu bir eşik hatası değil, dağıtılmış dinlenme kapısının
(`idle_gate`, eğitim işletim pencerelerinden türetilmiş, bu ADR'nin parametresi değil) IMU 1'in yer gürültüsünü
(ivme AC RMS ≈ 0,08–0,09 m/s², kapı 0,060; arşivli tanı: `tani_imu_acrms.json`) "çalışıyor" saymasıdır. Kapı değiştirilmedi; değiştirmek jüri
davranışını etkileyen ayrı bir karar olur.

Yorum (karar değil): ölçülebildiği her yerde (kart ham dinlenmesi, iki doğrulama IMU'su) yanlış bayrak yok ve tüm
enjeksiyonlar 1–2 pencerede yakalandı. Eşiklere göre pay: norm, g0'a göre mutlak sapma kartta (B1, 0,9883–0,9916 g)
en çok ≈ %1,2, doğrulama IMU'larında en çok ≈ %0,4 ↔ mutlak eşik %3 (kartta pay yalnızca ≈ 2,5 kat); cihazın kendi
tabanına göre sapma en çok %0,2 ↔ eşik %2; jiroskop artığı ≤ 0,19 °/s ↔ 0,5 °/s. Ancak: (1) kart verisinde sıcaklık yok, (c) kartta hiç
denenmedi; doğrulama verisinde sıcaklık aralığı < 1 °C olduğundan `sicaklik_iliskili` dalı gerçek veride hiç
çalışmadı (yalnız birim testinde); (2) kart B1 yalnız 60 s; uzun dinlenmede (ısınma) jiroskop tabanının 0,5 °/s'yi
aşıp aşmadığı bilinmiyor (B2 vekili 10 dk'da en çok 0,13 °/s gösteriyor). İzleyici `TINY_AERO_CONSISTENCY=1` ile
açılabilir; kart koşusu için `scripts/board_consistency_check.sh` hazır (ARM64 kapsayıcısında `--dry-run` geçti,
çıktısı SİMÜLASYON olarak etiketli).

### Kart koşusu (2026-12-17; bilgi, karara girmez)

Gerçek O1, kart hareketsiz, enjeksiyon yok, `scripts/board_consistency_check.sh` (`scripts/board_pending.sh`
içinden); kanıt [`benchmarks/o1_2026-12-17/tutarlilik/`](../../benchmarks/o1_2026-12-17/tutarlilik/OZET.md)
(`ozet.json`, `simulated: false`). 480 s dinlenmede bayrak açılışı 0; son görüntüde yerçekimi normu 1,016 g, eğim
0,03°, jiroskop artığı 0,024 °/s; son pencerede kalıp sıcaklığı 40,2 °C, bias ↔ sıcaklık etiketi
`kararli` (izleyicinin sıcaklık aralığı 1,15 °C; sıcaklık dalı yine anlamlı bir aralık görmedi). Ön kayıt gereği bu koşu yukarıdaki olumsuz kararı değiştirmez.

### Bilinen tasarım sınırları (değerlendirmeden sonra yazıldı; davranış ve eşikler değiştirilmedi)

- **Taban bir kez öğrenilir.** `n0` ve `b0` açılıştan sonraki ilk 3 s dinlenmeden alınır ve bir daha yenilenmez.
  Soğuk açılan kartta uzun dinlenme boyunca jiroskop ısınma kayması artığı 0,5 °/s'nin üstüne taşırsa
  `jiroskop_tutarsiz` açılabilir. Kartta sıcaklıklı uzun dinlenme kaydı olmadığından bu ölçülmedi.
- **Dönüş integrali sınırsız.** `rot` = `∫|ω − b0|` bir dinlenme aralığı boyunca (aralık bölünmedikçe) sınırsız
  toplanır. Saatlerce süren dinlenmede kalan bias ve gürültü `rot`'u büyütür; `ivme_tutarsiz` toleransı
  (2° + `rot`) genişler ve ivme denetimi sessizce duyarlılığını yitirir. Olası çözüm (kayan ufuk ya da üst sınır)
  ayrı bir ADR'ye kalır.
- **Kalıcılık sayaçları aralıklar arası taşınır.** `_bad_run` / `_ok_run` dinlenme dışı boşluklarda sıfırlanmaz;
  aralarında saatlerce hareket olan iki kötü dinlenme penceresi "ardışık" sayılır.
- Bu üç madde, kart sıcaklıklı koşusu (`scripts/board_consistency_check.sh`) incelendiğinde açılacak izleyen ADR'de
  ele alınacak; bu ADR'nin ön kayıtlı davranışı değiştirilmedi.

### Plandan sapmalar

- Yok. Betik, eşikler ve veri kümeleri ön kayıttaki gibi kullanıldı. IMU 1'in neden dinlenme penceresi vermediği
  değerlendirmeden **sonra** tanı amaçlı bakıldı (`ac_rms`, NO_FAULT4 ilk yer parçası); bu sonuçlara ya da karara
  geri beslenmedi. Tanının komutu ve çıktısı inceleme sonrası arşivlendi (`training/consistency_diag.py acrms`,
  `tani_imu_acrms.json`): yerde ilk 20 s'de IMU 1'in 172 geçerli penceresinin tamamı ivme kapısının üstünde
  (ortanca 0,092 m/s²), IMU 0/2'nin ortancası ≈ 0,015 m/s².
- İnceleme sonrası (karar ve sayıları değiştirmeyen) düzeltmeler: ilk ARM64 maliyet ölçümünün (`arm64_maliyet.json`)
  komutu arşivlenmemişti; ölçüm arşivli betikle (`consistency_diag.py cost`) yeniden koşuldu
  (`arm64_maliyet_yeniden.json`, ort. 74 µs, p99 129 µs). Kart betiği sertleştirildi (600 s kesin zaman aşımı, sudo
  altında çıktının kullanıcıya geri verilmesi, kart kipinde `TINY_AERO_DRY_RUN`'ın kaldırılması, `OZET.md`
  etiketinin `ozet.json` `simulated` alanından alınması, ham CSV'nin ilk satırında kaynak/SİMÜLASYON notu) ve
  ARM64 kuru çalıştırması yeni betikle tekrarlandı. Panoda tutarlılık olayları olay tablosunda kendi türüyle
  ("tutarlılık") gösteriliyor; `run_stream` son geçerli sıcaklığı `temp_c=None` örneğiyle silmiyor. Sunucu
  sağlayıcısını gösteren çekirdek sürüm dizesi kuru çalıştırma JSONL'ının `identity` kaydında da gizlendi.
