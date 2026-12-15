# ADR-0023: Eğitim süzgecini kopyalayan canlı sensör zinciri (ön kayıt)

- Durum: Önerildi. **Öykünme çalıştırılmadan ve kart ölçümü yapılmadan önce yazıldı** (2026-12-15). "Karar"
  bölümü sonuçlar görüldükten sonra değiştirilmez; sapma olursa "Sonuç" bölümünde gerekçesiyle yazılır.
- İlgili: [ADR-0020](0020-in-domain-statistical-rigour.md) (f) (DLPF öykünmesi, `dlpf_taramasi.json`),
  [ADR-0013](0013-remote-board-demo.md) (öz-test uyarımı), [SENSOR_INTEGRATION.md](../SENSOR_INTEGRATION.md) §3b, §5.
- Sonuç dosyaları: öykünme `benchmarks/dogrulama_2026-12-16/dlpf_zincir.json`; kart
  `benchmarks/o1_<tarih>/sensor_chain/` (`scripts/board_chain_check.sh`). Mevcut sonuç dosyaları değiştirilmez.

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

(Öykünme ve kart ölçümünden sonra eklenecek.)
