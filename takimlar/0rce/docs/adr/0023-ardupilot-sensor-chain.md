# ADR-0023: Eğitim süzgecini kopyalayan canlı sensör zinciri (ön kayıt)

- Durum: Kabul, uygulandı (isteğe bağlı zincir); öykünme kural 1'i geçti, 2026-12-15 kart denetimi kural 2'yi
  geçmedi, varsayılan `dlpf`. **Öykünme çalıştırılmadan ve kart ölçümü yapılmadan önce yazıldı** (2026-12-15). "Karar"
  bölümü sonuçlar görüldükten sonra değiştirilmez; sapma olursa "Sonuç" bölümünde gerekçesiyle yazılır.
- İlgili: [ADR-0020](0020-in-domain-statistical-rigour.md) (f) (DLPF öykünmesi, `dlpf_taramasi.json`),
  [ADR-0013](0013-remote-board-demo.md) (öz-test uyarımı), [SENSOR_INTEGRATION.md](../SENSOR_INTEGRATION.md) §3b, §5.
- Sonuç dosyaları: öykünme `benchmarks/dogrulama_2026-12-16/dlpf_zincir.json`; kart
  `benchmarks/o1_2026-12-15/sensor_chain/` (`scripts/board_chain_check.sh`). Mevcut sonuç dosyaları değiştirilmez.

## Bağlam

UAV-FD kaydı ArduPilot'un yazılım süzgecinden geçmiştir: `INS_ACCEL_FILTER` 20 Hz, `INS_GYRO_FILTER` 46 Hz.
ArduPilot bu süzgeci `LowPassFilter2p` ile uygular: ön bükmeli (pre-warped) çift doğrusal dönüşümle tasarlanmış
2. derece Butterworth. Canlı zincir bugün bu süzgeci kopyalamıyor. Bunun yerine ICM-20948'in yonga üstü DLPF'sini en
yakın bantta kullanıyor (ivme 23,9 Hz, jiroskop 51,2 Hz). DLPF'nin süzgeç türü veri sayfasında yazmıyor.

ADR-0020 (f) öykünmesinde (kart ölçümü değildir) doğrulama gerçek veri F1'i (2 sınıf görünümü) zincirsiz
referansta **0,8938**. Ardışık modda mevcut ayar 0,4574 veriyor, ama bu mod veriye ikinci kez süzgeç uyguladığı
için gerçekçi değil. Eğitim süzgecinin **yerine** DLPF'nin konduğu "yerine koyma" modunda mevcut ayar **0,7900**
veriyor. Bugünkü canlı zincir için en gerçekçi tahmin budur.

Öneri: yonganın DLPF'sini geniş tutmak, eğitim süzgecini yazılımda aynı tasarımla uygulamak ve 375 Hz'e indirmek.
Bu zincir yapısı gereği referansa yakın çıkmalıdır. Bu yüzden öykünme bir **tutarlılık denetimidir**, kart üstü
doğruluk iddiası değildir.

## Karar (protokol, değiştirilmez)

### Zincirler (`--sensor-chain` / `$TINY_AERO_SENSOR_CHAIN`)

| Ad | Yonga | Yazılım | Çıkış |
|---|---|---|---|
| `dlpf` (mevcut, **varsayılan kalır**) | ACCEL_DLPFCFG 4 (23,9 Hz), GYRO_DLPFCFG 3 (51,2 Hz), bölücü 2 → 375 Hz; `poll` ya da `fifo` | yok | 375 Hz |
| `ardupilot-1125` | DLPFCFG 7 (ivme 473 Hz, jiroskop 361,4 Hz), bölücü 0 → 1125 Hz; yalnızca `fifo` | 2. derece Butterworth ivme 20 Hz / jiroskop 46 Hz, 1125 Hz'de; ardından 3'te 1 seyreltme | 375 Hz |
| `ardupilot-375` | DLPFCFG 2 (ivme 111,4 Hz, jiroskop 119,5 Hz), bölücü 2 → 375 Hz; yalnızca `fifo` | aynı süzgeç, 375 Hz'de; seyreltme yok | 375 Hz |

- Yazılım süzgeci `LowPassFilter2p` ile aynı tasarımdır: `k = tan(π fc / fs)`, Q = 1/√2. Katsayılar
  `scipy.signal.butter(2, fc / (fs/2))` ile aynıdır (testle denetlenir).
- Süzgeç durumu ilk örnekte kararlı hâlde başlar (ArduPilot'ta da böyledir). FIFO sıfırlamasından, zaman
  boşluğundan (> 1,5 giriş periyodu) ya da `valid == 0` örnekten sonra süzgeç ve seyreltme fazı yeniden başlar.
  Geçerlilik bitleri, öz-test etiketleri ve zaman damgaları çıkışa taşınır. Seyreltmede tutulan örnek grubun en
  yenisidir; geçerlilik grup içinde VE ile birleştirilir.
- Çıkış hızı manifestteki 375 Hz ile aynıdır. Doğrulayıcı ve pencereleme değişmez.

### Öykünme ("yerine koyma" biçimi; `python -m training.dlpf_sweep --chain`)

- **Veri:** doğrulama bölmesinin tüm pencereleri (gerçek + yarı sentetik darbe). Test uçuşları yüklenmez
  (`rigour_common.assert_no_test`); `test-seti/` okunmaz. Dondurulmuş jüri ONNX'i, CPU FP32.
- **Eğitim süzgeci modeli `H_train`:** 2. derece Butterworth, 20 Hz / 46 Hz, 1125 Hz'de çift doğrusal dönüşüm.
  ADR-0020 (f) "yerine koyma" ile aynıdır.
- **Pencere başına adımlar:** 375 → 1125 Hz çok fazlı yukarı örnekleme. Ardından `H_chip / H_train` eşitlemesi
  (eğitim süzgeci çıkarılır, yonga DLPF'si 3 dB bandında 2. derece Butterworth ile yaklaşıklanır). Sonra
  `H_chip`'ten geçmiş veri sayfası beyaz gürültüsü eklenir (ivme 230 µg/√Hz, jiroskop 0,015 °/s/√Hz, tohum 7).
  - `ardupilot-375`: önce 3'te 1 seyreltme (yonga 375 Hz verir), sonra ±8 g / ±2000 °/s LSB nicemleme, sonra
    375 Hz'de yazılım süzgeci.
  - `ardupilot-1125`: önce nicemleme, sonra 1125 Hz'de yazılım süzgeci, sonra 3'te 1 seyreltme.
  - Süzgeç katsayıları çalışma zamanı modülünden alınır (`tiny_aero.sensors.chain`). Her pencere kararlı hâlde başlar.
- **Taban:** aynı kodla ADR-0020 (f) mevcut ayar "yerine koyma" (23,9 / 51,2 Hz) yeniden hesaplanır.
  `dlpf_taramasi.json` değeri 0,7900 ile aynı çıkmalıdır. Çıkmazsa fark yazılır ve yeni değer taban olarak kullanılır.
- **Ölçüler:**
  - birincil: gerçek veri macro F1, 2 sınıf görünümü (`real_macro_f1_2class`);
  - ikincil, karara girmez: 3 sınıf macro F1, resmî gerçek veri F1, sınıf duyarlılıkları (Wilson %95), gerçek
    pencerelerde "darbe" çağrısı.
- **Bilgi amaçlı (karara girmez):** sentetik durgun kart (yalnızca yerçekimi + gürültü, sinyal yok). Her zincirde
  25 s akış, 128 örnek pencere, 32 adım. Manifestteki boşta kapısını geçen pencere oranı.

### Karar kuralı

1. **Öykünme koşulu:** zincirin doğrulama gerçek veri F1'i (2 sınıf) **≥ 0,8738** (= 0,8938 − 0,02).
2. **Kart koşulu** (`scripts/board_chain_check.sh`, kart masada hareketsiz, aynı oturumda):
   - 600 s dinlenme koşusunda (TIDL):
     - geçersiz pencere 0;
     - `fifo_resets` 0 ve `read_errors` 0;
     - etkin hız 375 Hz ± %1;
     - boşta oranı ≥ 0,99;
     - sınıflandırıcı alarmı (`ANOMALY` olayı) 0;
     - süreç CPU'su (kullanıcı + sistem / duvar saati, bir çekirdek = %100), aynı oturumdaki `dlpf` koşusundan en
       çok **10 puan** fazla.
   - Öz-test 8 Hz kare dalga koşusu (zincirle öğrenilmiş taban): her kare dalga diliminde cihaz anomalisi
     algılanır ve dinlenmede yanlış cihaz bölümü 0'dır (`scripts/rehearsal_summary.py` çıkış 0).
3. **Benimseme:** bir zincir canlı varsayılan olur **yalnızca 1 ve 2 birlikte geçerse**. İki zincir de geçerse
   `ardupilot-375` seçilir: 1125 Hz FIFO gerektirmez, uyanma sayısı daha azdır ve FIFO payı daha geniştir
   (42 çerçeve = 375 Hz'de 112 ms, 1125 Hz'de 37 ms). Hiçbiri geçmezse varsayılan `dlpf` kalır ve kod isteğe
   bağlı olarak durur. Kart ölçümü yapılmadan, öykünme sonucu ne olursa olsun varsayılan `dlpf` kalır.
4. **Raporlama:** kazanç "yerine koyma öykünmesinde 0,79 → x" diye yazılır ve "tutarlılık denetimi" olarak
   adlandırılır. Kart üstü doğruluk iddia edilmez (kartta etiketli titreşim yok).

### Kartta bilgi amaçlı ölçüm (karara girmez)

Öz-test kenarlarında 10–90 % yükselme süresi her zincir için ölçülür ve analitik Butterworth zincir tepkisiyle
karşılaştırılır: yonga DLPF'si (2. derece yaklaşımı) + yazılım süzgeci. Bu ölçüm "öz-test eyleyicisi dâhil tüm
zincir" diye etiketlenir: eyleyicinin kendi dinamiği bilinmiyor.

### Genel kurallar

- Test seti ve test uçuşları kullanılmaz. `model/`, `test-seti/`, `degerlendir.sh` ve `calistir.py` yolu
  değişmez. Jüri yolu sensör okumaz.
- Öğren ve izle tabanı zincire özgüdür: bir zincirle öğrenilmiş taban başka zincirle kullanılmaz (kart betiği her
  zincir için ayrı öğrenir).
- Varsayılan değişikliği, sonuçlar yazıldıktan sonra ayrı bir commit'le yapılır.

## Sonuç

### Öykünme (2026-12-15; `benchmarks/dogrulama_2026-12-16/dlpf_zincir.json`, kart ölçümü değildir)

Yukarıdaki protokol değiştirilmeden çalıştırıldı (kod commit'i JSON'da `git_commit`, bu ADR'yi ekleyen ön kayıt
commit'i `adr_commit`). Test uçuşları ve `test-seti/` kullanılmadı (`test_flights_used: false`). Zincirsiz referans
gerçek veri F1 (2 sınıf) **0,8938**, kural 1 eşiği **0,8738**.

| Zincir | Gerçek veri F1 (2 sınıf) | Fark (referans) | 3 sınıf F1 | Resmî gerçek veri F1 | Kural 1 |
|---|---|---|---|---|---|
| `dlpf`, yerine koyma (taban) | 0,7900 | −0,1038 | 0,8596 | 0,5267 | (taban) |
| `ardupilot-1125` | **0,9031** | +0,0093 | 0,9348 | 0,6020 | **geçti** |
| `ardupilot-375` | 0,6204 | −0,2734 | 0,7466 | 0,4136 | geçmedi |

- Taban yeniden üretildi: `dlpf_taramasi.json` ile aynı, 0,7900 (`reproduces_dlpf_taramasi: true`).
- Sınıf duyarlılıkları (Wilson %95):
  - `ardupilot-1125`: normal 0,869 [0,846–0,889], titreşim 0,946, darbe 0,999.
  - `ardupilot-375`: titreşim duyarlılığı 0,607'ye düşüyor.
- Sentetik durgun kart (bilgi amaçlı): üç zincirde de boşta oranı 1,0.
- **Rapor cümlesi:** yerine koyma öykünmesinde `ardupilot-1125` ile 0,79 → 0,90. Bu bir tutarlılık denetimidir,
  kart üstü doğruluk değildir.

**Ek tanı (ön kayıtta yok; ilk çalıştırmadan sonra eklendi, karar sayılarını değiştirmez).** Her zincirin eğitim
süzgecine göre analitik kazancı `|H_zincir(f)| / |H_train(f)|` ile hesaplandı (JSON
`additional_not_preregistered_gain_vs_training_filter`):

| Zincir | İvme 100 Hz | İvme 150 Hz | Jiroskop 100 Hz |
|---|---|---|---|
| `ardupilot-1125` | 1,000 | 1,000 | 0,999 |
| `ardupilot-375` | 0,478 | 0,089 | 0,549 |
| `dlpf` | 1,428 | 1,429 | 1,229 |

375 Hz'de çift doğrusal dönüşüm Nyquist'e (187,5 Hz) yakın frekansları 1125 Hz tasarımından çok daha fazla
bastırıyor: ~100 Hz'deki sızıntı yaklaşık yarıya iniyor. Olası açıklama (ölçülmedi): model bu ~100 Hz rotor
bileşenini kullanıyorsa başarım bu yüzden düşer; dolaylı destek 100 Hz örneklemeyle F1'in düşmesidir
(`EXPERIMENTS.md` E-RATE), frekans bandı başına ablasyon yapılmadı. Kesin olan şu: "aynı süzgeç" yalnızca aynı
örnekleme hızında aynıdır. Bu yüzden ön kayıttaki "iki zincir de geçerse 375 Hz" tercihi devreye girmedi.

### Kural 3'e göre şimdiki durum

- Kural 1'i yalnızca `ardupilot-1125` geçti; kart denetiminin adayı odur (`board_chain_check.sh --candidate`
  varsayılanı).
- Kart denetimi 2026-12-15'te yapıldı ve **kural 2'yi geçmedi** (aşağıda). Kural 3 gereği varsayılan zincir `dlpf`
  kalır; `ardupilot-*` zincirleri isteğe bağlı seçenek olarak durur.

### Kart ölçümü

2026-12-15, T3 Gemstone O1 (uzaktan erişim kartı, masada hareketsiz), TIDL, FIFO okuma; ayrıntı
`benchmarks/o1_2026-12-15/sensor_chain/karar.json` ve `OZET.md`. **Sonuç: kural 2 geçmedi → varsayılan `dlpf`.**

| Denetim (kural 2, aday `ardupilot-1125`, 600 s) | Ölçülen | Sonuç |
|---|---|---|
| geçersiz pencere | 0 / 7031 | geçti |
| `fifo_resets` 0 ve `read_errors` 0 | 3 sıfırlama, 1 okuma hatası (88 örnek düştü) | **kaldı** |
| etkin hız 375 Hz ± %1 | 376,68 Hz | geçti |
| boşta oranı ≥ 0,99 | 1,00 | geçti |
| `ANOMALY` olayı 0 | 0 | geçti |
| CPU ≤ `dlpf` + 10 puan | %68,2 (`dlpf` %31,6; +36,6 puan) | **kaldı** |
| öz-test 8 Hz, `rehearsal_summary.py` çıkış 0 | 0 (her dilimde ~0,3 s içinde cihaz anomalisi) | geçti |

Yorum (ölçüme dayalı, nedeni ayrıca kanıtlanmadı):
- CPU farkı beklenen yönde: 1125 Hz'de üç kat örnek okunup süzülüyor ve SPI okuma sayısı artıyor.
- FIFO sıfırlamaları, öykünme sırasında öngörülen riskle uyumlu (1125 Hz'de FIFO payı 37 ms). Aynı oturumdaki
  `dlpf` referansında da 2 FIFO sıfırlaması ve 33 düşen örnek görüldü; yani paylaşımlı uzaktan erişim kartında
  zamanlama sarsıntısı sıfır değil, aday zincirde ise daha sık.
- Bilgi amaçlı `ardupilot-375` dinlenmesi (180 s): 0 sıfırlama, 0 okuma hatası, CPU %35,9. Bu zincir kural 1'i
  (öykünme) geçmediği için aday değildir.
- Basamak tepkisi (öz-test kenarı, ivme t50 medyanı): `dlpf` ~6,7 ms, `ardupilot-1125` ~12,1 ms,
  `ardupilot-375` ~13,6 ms; yazılım süzgecinin eklediği gecikme beklenen büyüklükte.

Bu olumsuz sonuç saklanmaz: öykünmedeki 0,79 → 0,90 kazancı gerçek, ama ön kayıtlı kart koşulları bu kartta
sağlanmadı. Olası sonraki adım (ön kayıt gerekir, yapılmadı): 1125 Hz FIFO'yu daha sık boşaltan ya da
okuma iş parçacığını önceliklendiren bir sürücü değişikliği ve yeni bir kart denetimi.

Ek (2026-12-15): bu adım [ADR-0027](0027-sensor-chain-v2.md) ile ön kayda alındı (sensör zinciri v2; kart
dışı E1 geçti; kart denetimi `scripts/board_chain_v2_check.sh` 2026-12-16'da yapıldı ve geçmedi: 6 FIFO
sıfırlaması, süreç CPU'su `dlpf`'den 15,82 puan fazla; varsayılan `dlpf`).

### Plandan sapmalar (gerekçeli)

- CLI seçenekleri planda `{dlpf, ardupilot}` idi; iki değişken ayrı ölçüleceği için `dlpf`, `ardupilot-375`,
  `ardupilot-1125` oldu.
- 1125 Hz FIFO'nun 37 ms'lik payı için iki önlem eklendi (§3b ile uyumlu, `dlpf` + `fifo` yolunun ölçülmüş
  davranışını değiştirmez):
  - `cmd_live` kimlik kaydını sensörü açmadan önce hazırlar.
  - Sürücü, ilk örnek teslim edilmeden dolan FIFO'yu bir kez boşaltır. Bu sıfırlama sayılmaz, ama
    `fifo_startup_flush` meta'sıyla ve `startup_flushes` sayacıyla görünür kalır.
- Kart betiğinin yardımcıları ayrı bir dosyadadır (`scripts/board_chain_check.py`: CPU ölçümü, basamak tepkisi,
  karar). Böylece kart üstünde scipy gerekmez.

Bağımsız incelemeden sonra, **kart ölçümünden önce** (2026-12-15) yapılan düzeltmeler. Kural 2'nin metni
değişmedi; aşağıdakiler kodun kurala uymasını sağlar ya da kuralın belirtmediği ayrıntıları sabitler:

- **Öz-test ölçütü.** Karar yardımcısının ilk sürümü kural 2'nin istediği `rehearsal_summary.py` çıkış 0'ından
  zayıftı: yalnızca algılama gecikmesine ve dinlenmede yanlış bölüme bakıyordu; bölümün uyarım kapanınca bitmesini,
  arka ucu, hatayı ve sensör sorunlarını denetlemiyordu. Şimdi betik çıkış kodunu `selftest_<zincir>_rc.txt`'ye
  yazar ve karar hem bu kodun 0 olmasını hem aynı ölçütün özet dosyasında sağlanmasını ister.
- **600 s.** Kural 600 s'lik dinlenme koşusu diyor; ilk sürüm bunu yalnızca betik süresiyle sağlıyordu ve
  `--quick` provası da aynı klasöre `"pass": true` yazabilirdi. Şimdi karar, aday koşusunun ölçülen süresi
  600 s'nin %1 altından kısaysa geçmez (koşu `--seconds 600` ile başlatılır; %1 pay ön kayıtta yoktu). `--quick`
  kararı her zaman `"quick": true, "pass": false` yazar ve ayrı klasöre gider; dolu klasöre yazılmaz.
- **`dlpf` referansının süresi.** Ön kayıt süre belirtmedi; ilk sürüm 300 s kullanıyordu. Süreç CPU'su açılış
  maliyetini de içerdiği için 300 s'lik referans 600 s'lik adaya göre yüksek çıkar ve karşılaştırmayı aday lehine
  kaydırır. Referans artık adayla aynı, 600 s (oturum ~5 dk uzar, tahmini 30–40 dk). Duvar saati süreleri
  `karar.json`'a yazılır.
- **Başlangıç boşaltmasının "`fifo_resets` 0" koşuluna etkisi.** İlk örnek teslim edilmeden dolan FIFO'nun tek
  boşaltması `fifo_resets`'e girmez, yani bu koşul onu yakalamaz. Akıştan örnek kaybolmadığı için bilinçli olarak
  böyle bırakıldı. Görünür olması için sayı (`startup_flushes`) zincirli koşuların `sensor_stats`'ına ve
  `karar.json`'a (`candidate_rest`) yazılır; ilk sürümde yalnızca süreç içinde görünüyordu.
- **Zaman damgası yeniden çapalaması.** Protokol "> 1,5 giriş periyodu zaman boşluğu süzgeci yeniden başlatır"
  diyor. Sürücü, yonga saati nominalden yavaşsa zaman çizelgesini ileri sıçratarak düzeltir
  (`timestamp_reanchor`); FIFO çerçeveleri kesintisiz olduğu hâlde bu sıçrama boşluk sayılıyordu. Simülatörde %4
  yavaş yonga (1080 Hz) ile 20 s'de 64 gereksiz yeniden başlatma görüldü. Şimdi FIFO sıfırlaması ya da kayıp
  çerçeve eşlik etmeyen yeniden çapalama boşluk sayılmaz (`chain_reanchor_continued` sayacı). Gerçek boşluklar ve
  FIFO sıfırlamaları değişmeden yeniden başlatır. Öykünme sayıları etkilenmez (öykünme pencere başına kararlı
  hâlde başlar; bu akış mantığını kullanmaz). Yeniden başlatmalar nedenine göre `karar.json`'a yazılır.
