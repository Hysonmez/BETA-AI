# Sensör entegrasyonu: kart üstü ICM-20948

Son güncelleme: 2026-12-18 (ADR-0034 KALDI, varsayılan okuma kipi yeniden `poll`).

> **Varsayılan okuma kipi: yoklama (`poll`); donanım FIFO'su (`fifo`) isteğe bağlı** (`--imu-read-mode fifo` /
> `TINY_AERO_IMU_READ_MODE=fifo` / servis yapılandırmasında `"imu_read_mode": "fifo"`). 2026-12-18'de
> [ADR-0034](adr/0034-fifo-default-read-mode.md) ile varsayılan `fifo` yapıldı (gerekçe: 2026-12-17'de yoklama kipi
> 45,9 dk dinlenmede pencerelerin %4,0'ını geçersiz kıldı ve ADR-0029 kapısını K3'te kaldırdı), ama ön kayıtlı kart
> kabul protokolü aynı gün **KALDI** ve varsayılan ön kayıt gereği `poll`'a geri alındı
> ([`benchmarks/o1_2026-12-18/`](../benchmarks/o1_2026-12-18/OZET.md)): A bölümünde (ADR-0029 kapısı FIFO ile yeni
> koşu) K1, K2, K4 ve K3 "önce" geçti, K3 "sonra" fazında geçersiz pencere 0 iken **1 FIFO sıfırlaması pencereleyici
> tamponunu sıfırladı** (K3 her `window_reset`'i alarm sayar); B bölümü (30 dk dinlenme öğren-izle, FIFO) **geçti**:
> 0 / 21.093 geçersiz pencere, 0 anomali, 4 FIFO sıfırlaması, 375,60 Hz. Bu, kartta şimdiye kadarki en güçlü dinlenme
> kanıtıdır. Geri alınan `poll` aynı protokolü kayıtlı kanıtla daha geniş farkla geçemez (2026-12-17: K3 141 / 27
> geçersiz pencere; dinlenmede %4,0). Demo çekimi FIFO'yu açıkça seçer (`TINY_AERO_IMU_READ_MODE=fifo`).
> Aşağıdaki tarihli durum notu ADR-0034'ten öncedir.
>
> **Durum (2026-12-14):** o zamanki varsayılan **yoklamalı okuma kipi (`poll`) gerçek O1 kartında çalıştırıldı**
> ([`benchmarks/o1_2026-12-11/README.md`](../benchmarks/o1_2026-12-11/README.md) §4, §5, §9): kısa okumada
> 375,0 Hz ve 0 kayıp, öz-test tepkisi ölçüldü; ancak 15 dakikalık dayanıklılık testinde etkin hız 372,0 Hz'e
> düştü ve pencerelerin %2,4'ü `timestamp_gap` ile geçersiz sayıldı (§9). Bunun için eklenen **donanım FIFO kipi
> (`fifo`) 2026-12-14'te kartta doğrulandı**: 240 s TIDL testinde geçersiz pencere 0, etkin hız 376,6 Hz
> ([`benchmarks/o1_2026-12-14/`](../benchmarks/o1_2026-12-14/OZET.md), §3b). FIFO isteğe bağlıdır
> (`--imu-read-mode fifo` / `TINY_AERO_IMU_READ_MODE`); o tarihte varsayılan `poll` kaldı (2026-12-18'de bir gün
> `fifo`, ADR-0034 KALDI ile geri alındı). **Öz-test uyarımı FIFO kipinde de 2026-12-14'te kartta çalıştı** (önceki video çekimi 2026-12-14: 609 pencerede geçersiz 0;
> 2026-12-18 teslim videosu v2 çekimi: 562 pencerede geçersiz 0; §3b "Öz-test"). DLPF seçimi ile eksen dönüşümü (§5, §6) hâlâ kartta
> doğrulanmadı.

## 1. Donanım bağlantısı

| Alan | Değer | Kaynak |
|---|---|---|
| Sensör | TDK InvenSense ICM-20948 (3 eksen ivme + 3 eksen jiroskop + AK09916 manyetometre) | docs.t3gemstone.org, O1 IMU sayfası |
| Arayüz | SPI, kullanıcı alanında `/dev/spidev0.3` (IIO sürücüsü yok, doğrudan `SPI_IOC_MESSAGE` ioctl) | O1 IMU sayfası; temel aygıt ağacı `invensense,icm20948-spidev` |
| SPI modu | Mod 3 (CPOL=1, CPHA=1), 8 bit/kelime | Veri sayfası; `SpidevTransport` |
| Saat | ≤ 7 MHz (aygıt ağacı `spi-max-frequency = 7000000`); sürücü varsayılanı 1 MHz | `SPI_MAX_SPEED_HZ`, `speed_hz=1_000_000` |
| Okuma | Adres baytının 7. biti = 1 (`READ_FLAG = 0x80`), ardından ardışık (burst) okuma | Veri sayfası |
| Kullanılan kanallar | İvme, jiroskop, sıcaklık. Manyetometreye (yardımcı I2C) dokunulmaz | `icm20948_spi.py` |

Kod: `src/tiny_aero/sensors/icm20948_spi.py` — `SpidevTransport`, `Icm20948Config`, `Icm20948Provider`
(`SensorProvider` arayüzü, `is_live=True`). Yalnızca Python standart kütüphanesi kullanılır. CLI:
`python -m tiny_aero live --backend tidl --device /dev/spidev0.3 --seconds 30`.

## 2. Yazmaç haritası özeti (kullanılanlar)

| Banka | Adres | Ad | Kullanım |
|---|---|---|---|
| hepsi | 0x7F | `REG_BANK_SEL` | Banka seçimi (`bank << 4`) |
| 0 | 0x00 | `WHO_AM_I` | Beklenen değer **0xEA** |
| 0 | 0x03 | `USER_CTRL` | `I2C_IF_DIS` (0x10): yalnızca SPI |
| 0 | 0x06 | `PWR_MGMT_1` | `DEVICE_RESET` (0x80), `SLEEP` (0x40) |
| 0 | 0x07 | `PWR_MGMT_2` | (varsayılan: tüm eksenler açık) |
| 0 | 0x03 | `USER_CTRL` | `FIFO_EN` (0x40): yalnızca `fifo` kipinde |
| 0 | 0x12 / 0x1B | `INT_ENABLE_2` / `INT_STATUS_2` | `FIFO_OVERFLOW_EN` / `FIFO_OVERFLOW_INT` [4:0] (okununca temizlenir); INT bacağı kullanılmaz |
| 0 | 0x2D–0x3A | `ACCEL_XOUT_H` … `TEMP_OUT_L` | 14 baytlık blok: ivme (6), jiroskop (6), sıcaklık (2); büyük-endian int16 |
| 0 | 0x66 / 0x67 | `FIFO_EN_1` / `FIFO_EN_2` | `fifo`: `FIFO_EN_1` = 0, `FIFO_EN_2` = 0x1E (ivme + jiroskop X/Y/Z, sıcaklık yok) |
| 0 | 0x68 / 0x69 | `FIFO_RST` / `FIFO_MODE` | Sıfırlama 0x1F sonra 0x00; kip 0x1F = anlık görüntü (dolunca yazmayı keser) |
| 0 | 0x70–0x72 | `FIFO_COUNTH/L`, `FIFO_R_W` | Bayt sayısı (13 bit, tek ardışık okuma); veri kapısı (ardışık okuma adres artırmadan FIFO'dan bayt çeker) |
| 2 | 0x00 | `GYRO_SMPLRT_DIV` | Jiroskop örnekleme bölücüsü |
| 2 | 0x01 | `GYRO_CONFIG_1` | `GYRO_DLPFCFG` [5:3], `GYRO_FS_SEL` [2:1], `GYRO_FCHOICE` [0] |
| 2 | 0x09 | `ODR_ALIGN_EN` | İvme/jiroskop ODR hizalama |
| 2 | 0x10–0x11 | `ACCEL_SMPLRT_DIV_1/2` | İvme örnekleme bölücüsü (12 bit) |
| 2 | 0x14 | `ACCEL_CONFIG` | `ACCEL_DLPFCFG` [5:3], `ACCEL_FS_SEL` [2:1], `ACCEL_FCHOICE` [0] |
| 2 | 0x02 | `GYRO_CONFIG_2` | `XGYRO_CTEN`/`YGYRO_CTEN`/`ZGYRO_CTEN` [5:3] öz-test (DS-000189 §10.3); yalnızca `--stimulus selftest` ve `selftest` komutu yazar |
| 2 | 0x15 | `ACCEL_CONFIG_2` | `AX/AY/AZ_ST_EN_REG` [4:2] öz-test (§10.16); oku-değiştir-yaz, diğer bitler korunur; kapanışta temizlenir |

Dönüşüm: ivme `raw × 9.80665 / LSB_per_g` (m/s²), jiroskop `raw × π/180 / LSB_per_dps` (rad/s), sıcaklık
`raw / 333.87 + 21` (°C). ±8 g için 4096 LSB/g, ±2000 °/s için 16,4 LSB/(°/s).

## 3. Başlatma sırası (`_init_chip`)

1. Banka 0; `PWR_MGMT_1 |= DEVICE_RESET`; 100 ms bekle.
2. `PWR_MGMT_1 &= ~SLEEP`; 20 ms bekle.
3. `USER_CTRL |= I2C_IF_DIS`.
4. `WHO_AM_I` oku; 0xEA değilse `SensorError` ve taşıyıcı kapatılır.
5. Banka 2: `GYRO_CONFIG_1` ← DLPFCFG + FCHOICE=1, sonra FS_SEL; `ACCEL_CONFIG` aynı düzen.
6. `GYRO_SMPLRT_DIV` ← div; `ACCEL_SMPLRT_DIV_1` ← 0, `ACCEL_SMPLRT_DIV_2` ← div; `ODR_ALIGN_EN` ← 1.
7. Banka 0'a dön.

Sıra, `t3gemstone/examples` deposundaki `imu` örneğine (Apache-2.0) başvurularak yeniden yazılmıştır; kod
kopyalanmamıştır.

Örnekleme (`poll` kipi; `fifo` için §3b): mutlak son tarihli zamanlama (sapma birikmez), gecikmeli okumalar `stats.late`/`stats.dropped`,
ardışık 10 SPI hatasında `SensorError`. Tümü 0xFF ya da 0x00 olan blok "veri yolu şüpheli" (`valid=0`);
±32767/−32768 ham değer doyma olarak işaretlenir.

## 3b. Okuma kipi: `poll` ve `fifo`

| | `poll` (varsayılan) | `fifo` |
|---|---|---|
| Nasıl | Ana makine zamanlayıcısı her periyotta (375 Hz'de 2,67 ms) 14 baytlık veri yazmaçlarını okur | Çip her örneği kendi 512 baytlık FIFO'suna yazar (12 bayt: ivme XYZ + jiroskop XYZ); sürücü her `fifo_drain_samples` periyotta (varsayılan 8 → 21,3 ms) tüm tam çerçeveleri boşaltır |
| Python süreci bekletilirse | Bir periyottan uzun her bekleme örnek kaçırır (`stats.late`, `stats.dropped`) | FIFO 42 tam çerçeve (375 Hz'de 112 ms) tutar; daha kısa beklemeler kayıpsızdır |
| Zaman damgası | Okuma anındaki saat | Nominal ODR'den yeniden kurulur (aşağıda) |
| Kartta | **Çalıştırıldı** (O1 README §4, §9); 15 dk'da %2,4, 2026-12-17 45,9 dk'da %4,0 geçersiz pencere | **Doğrulandı (2026-12-14):** 240 s, geçersiz pencere 0; 2026-12-18 30 dk dinlenmede 0 / 21.093 (aşağıda); ADR-0034 kabulü KALDI (1 tampon sıfırlaması) |

Neden: O1 dayanıklılık testinde (README §9) kayıplar, sürücünün zamanlayıcıyla tek tek okumasından geldi;
Linux süreci kısa süre beklettiğinde örnek kaçıyordu. FIFO bu bekleme süresini 112 ms'ye kadar çipin
tamponuna bırakır.

Seçim: `live`, `record` ve `learn` için `--imu-read-mode poll|fifo`; verilmezse `TINY_AERO_IMU_READ_MODE`
ortam değişkeni (betik değiştirmeden denemek için), o da yoksa **`poll`** (2026-12-18'de bir gün `fifo`'ydu;
[ADR-0034](adr/0034-fifo-default-read-mode.md) kabul protokolü KALDI, ön kayıt gereği geri alındı). Servis (`serve`)
için yapılandırma anahtarı `"imu_read_mode": "poll"|"fifo"` (varsayılan `poll`; servis ortam değişkenine bakmaz). Kod: `cli.imu_read_mode`,
`Icm20948Config.read_mode` (sürücü sınıfının kendi varsayılanı `poll` kalır; `selftest` ölçüm komutu onu kullanır).
`live` ve `serve` günlüğünün `identity` kaydı kullanılan kipi (`imu_read_mode`) ve zinciri (`sensor_chain`) yazar;
konsol da `IMU read mode: fifo|poll` satırını basar (FIFO satırı kipin isteğe bağlı olduğunu ve ADR-0034 KALDI'yı
söyler). ADR-0034 kabul protokolü (ADR-0029 kapısı FIFO ile yeni koşu + 30 dk dinlenme öğren-izle) 2026-12-18'de
KALDI (A: K3 "sonra" 1 tampon sıfırlaması, geçersiz pencere 0; B: GEÇTİ, 0 / 21.093 geçersiz pencere). Öz-test uyarımı (demo) FIFO kipinde kartta yalnızca bir oturumda sınandı (aşağıda "Öz-test").

`fifo` kipinin ayrıntıları (`icm20948_spi.py`, `Icm20948Provider._drain_fifo`):

- **Başlatma:** §3'teki sıra aynen yapılır (bölücü, DLPF, ölçek değişmez), sonra FIFO kapatılır,
  `FIFO_EN_1/2` temizlenir, anlık görüntü kipi ve taşma durum biti açılır, FIFO sıfırlanır, ivme + jiroskop
  FIFO'ya yönlendirilir ve `USER_CTRL.FIFO_EN` açılır.
- **Boşaltma döngüsü:** `INT_STATUS_2` (taşma) → `FIFO_COUNTH/L` → tam çerçeveler `FIFO_R_W` üzerinden,
  SPI aktarımı başına en çok `fifo_max_burst_frames` çerçeve (varsayılan 42 → 1 adres + 504 bayt; spidev
  çekirdek modülünün varsayılan tampon sınırının altında olması beklenir — bu sınır O1'de ölçülmedi) →
  `TEMP_OUT` bir kez.
- **Çerçeve çözme:** 12 bayt, veri yazmaçlarıyla aynı eksen sırası, bayt sırası ve işaret; ölçekleme,
  doyma ve "veri yolu şüpheli" işaretleri `poll` ile aynı koddan geçer (`_validity`).
- **Sıcaklık:** FIFO'ya yazılmaz; her boşaltmada `TEMP_OUT` bir kez okunur ve o boşaltmanın tüm
  örneklerinin `meta.temp_c` alanına yazılır (yavaş değişen bir büyüklük).
- **Zaman damgaları:** çerçeve `i` için `t_anchor + (i − i_anchor) × periyot` (sayaç tabanlı, birikimli
  yuvarlama yok). Her boşaltmada en yeni çerçevenin beklenen zamanı (sayı okunduktan sonraki saat − yarım
  periyot) ile tahmin karşılaştırılır; çapa farkın %10'u kadar, en çok çerçeve sayısının %2'si kadar
  kaydırılır. Böylece nominalden %2'ye kadar sapan bir çip saati basamaksız izlenir. Sayı okuması kendisi
  bir periyottan uzun sürdüyse karşılaştırma atlanır. Zaman çizelgesi saatin 8 periyottan fazla gerisinde
  kalırsa yeniden çapalanır (`meta.timestamp_reanchor`, görünür bir boşluk olur). Çip nominalden %2'den
  fazla hızlıysa zaman çizelgesi saatin önüne geçer; 8 periyottan fazla öndeyse her boşaltmada en çok yarım
  periyot geri çekilir (sıra bozulmaz, aynı `meta.timestamp_reanchor` işareti). Her iki düzeltme de
  `stats.timestamp_reanchors`'a sayılır.
- **Taşma:** `FIFO_OVERFLOW_INT` ya da sayı ≥ 512 → FIFO sıfırlanır (`stats.fifo_resets`). FIFO'daki çerçeveler
  de atılır; 512, 12'nin katı olmadığından dolu FIFO yarım çerçeveyle bitebilir. Sonraki ilk boşaltma saate
  yeniden çapalanır; iki zaman damgası arasındaki kayıp `stats.dropped`'a eklenir, ilk örnek
  `meta.fifo_reset = "overflow"` ve `meta.fifo_lost` taşır. **Kayıp gizlenmez:** zaman damgalarındaki gerçek
  boşluk doğrulayıcının `timestamp_gap` bulgusunu üretir.
- **Yarım çerçeve:** sayı 12'nin katı değilse (çip o anda yazıyor) o döngüde okunmaz, sonraki döngüye
  bırakılır. Art arda 2 döngü sürerse çerçeve hizası kaybolmuş sayılır ve FIFO sıfırlanır
  (`fifo_reset = "misaligned"`); hizası şüpheli veri asla çözülmez. Bu erteleme yüzünden
  `fifo_drain_samples` en çok 12'dir (3 × 12 = 36 < 42).
- **Hatalar:** SPI hatası `stats.read_errors`'a sayılır ve FIFO sıfırlanır (yarım okunmuş çerçeve hizayı
  bozabilir; `fifo_reset = "read_error"`). 512'den büyük sayı (ör. 0xFF okuyan boşta veri yolu) ve
  0,25 s'den (ya da 4 boşaltma periyodundan) uzun süre hiç dolmayan FIFO da okuma hatasıdır. Art arda
  `max_consecutive_errors` (10) hatada `SensorError`. Hiç örnek üretmeyen taşma/hiza sıfırlamaları da aynı
  sayaca girer: çerçeve düzeni hiç tutmazsa (ör. çipin FIFO çerçevesi varsayılan 12 bayt değilse) sürücü
  sonsuza dek sıfırlamak yerine `SensorError` verir (`... drains without a sample`).
- **Öz-test (ADR-0013). Durum: uygulandı, simülatörde sınandı, kartta 2026-12-14 ve 2026-12-18 demo çekimlerinde çalıştı.** `selftest`
  ölçüm komutu her zaman `poll` kullanır (go/no-go ölçümü O1'de çalıştırıldığı gibi kalır). Canlı öz-test
  uyarımı (`live --stimulus selftest*`) okuma kipini diğer koşular gibi seçer: varsayılan `poll`; FIFO kipi
  `--imu-read-mode fifo` / `TINY_AERO_IMU_READ_MODE=fifo` ile seçilir (konsolda bir satırla bildirilir; demo çekimi böyle yapılır). Kartta sonuç (2026-12-14, `benchmarks/o1_2026-12-14/demo_cekim/take_193452.*`):
  go/no-go ölçümünde (`poll`) öz-test oranı ivme 478,5 / jiroskop 1709,9; FIFO kipindeki demo çekiminde 609 pencerede
  geçersiz 0, cihaz anomalisi 8 Hz uyarımda 0,29 s, 3 Hz'de 0,28 s sonra, her uyarım kapanınca normale dönüş,
  dinlenmede alarm yok (aynı gün `poll` kipli ilk çekimde 236 / 609 geçersiz pencere). FIFO kipinde (`Icm20948Provider._fifo_stimulus_step`):
  - Kontrol dosyası her boşaltmadan sonra değerlendirilir; öz-test bitleri yalnızca **iki boşaltma
    arasında** yazılır (bank 2 oku-değiştir-yaz → bank 0), hiçbir zaman `FIFO_COUNT` ile `FIFO_R_W` okumaları
    arasına girmez. FIFO sıfırlanmaz; çip bank 2'deyken de çerçeve yazmaya devam eder.
  - Kare dalga kenarı, darbe sonu ve 120 s güvenlik kapanışı için ayrıca tam o ana uyanılır
    (`StimulusControl.next_change`), böylece anahtarlama 21,3 ms'lik boşaltma aralığına yuvarlanmaz ve 5 ms'lik
    darbe kaybolmaz.
  - Bitlerin yazıldığı an kaydedilir; her çerçevenin `stimulus` / `stimulus_mode` etiketi **kendi zaman
    damgasında** geçerli olan duruma göre verilir. Günlükteki `stimulus` kayıtları da bu yüzden örnek zaman
    damgalarıyla hizalıdır. Zaman damgaları yeniden kurulduğu için anahtarlamaya yarım periyottan yakın bir
    çerçeve komşu durumu taşıyabilir (simülatör testlerinde geçiş başına en çok 1 çerçeve).
  - Yazma hatası `stats.read_errors`'a sayılır; bitler "açık olabilir" sayılır (etiket 1) ve bir sonraki
    adımda yeniden yazılır. Kapanışta bitler her zaman temizlenir.
  - Doğrulayıcı gevşetilmedi: FIFO derinliğinden uzun bir duraklama öz-test sırasında da taşma sıfırlaması,
    `stats.dropped` ve `timestamp_gap` üretir.
  - Kartta bakılacaklar: öz-test bitlerinin yazılmasının gerçek çipte FIFO'yu bozup bozmadığı (simülatör bunu
    modellemez), `fifo_resets`/`dropped`/geçersiz pencere sayıları ve tepkinin `poll` kipindeki ölçümle uyumu.
- **Kuru çalıştırma** (`TINY_AERO_DRY_RUN=1`): simülatör FIFO'yu da modeller; FIFO hızı bölücüden
  hesaplanır.

Simülatör (`sim_icm20948.py`): `FIFO_EN`, `FIFO_EN_2`, `FIFO_MODE` (akış / anlık görüntü), `FIFO_RST`,
`FIFO_COUNTH/L`, `FIFO_R_W` ve okununca temizlenen `INT_STATUS_2` taşma bitleri; test kancaları
`split_next_frame` (yarım yazılmış çerçeve), `fifo_fail_reads` (yarıda kesilen okuma) ve doğrudan `fifo`
erişimi (hizanın kayması). Belgelenmiş yazmaç davranışının modelidir; gerçek çipin zamanlamasının değil.

**Kart doğrulaması (S6, 2026-12-14; [`benchmarks/o1_2026-12-14/dayaniklilik_fifo/`](../benchmarks/o1_2026-12-14/OZET.md)):**
aynı koşulda (kart masada hareketsiz, TIDL) `live --imu-read-mode fifo` 240 s çalıştırıldı ve 2026-12-11 `poll`
testiyle aynı betikle karşılaştırıldı (`karsilastirma.json`):

| | `fifo` (2026-12-14, 239,2 s) | `poll` (2026-12-11, 907,5 s) |
|---|---|---|
| Pencere / geçersiz | 2812 / 0 | 10.546 / 255 (`timestamp_gap`) |
| Etkin örnekleme (Hz) | 376,6 | 372,0 |
| Yanlış alarm (geçerli pencerede alarm etiketi, ANOMALY'ye geçiş) | 0, 0 | 0, 0 |
| Çıkarım ort. / p99 (ms) | 1,825 / 2,990 | 1,740 / 2,075 |
| Tepe bellek (MB) | 59,4 | 59,8 |

`sensor_stats` (`ozet.json`): `dropped` 0, `read_errors` 0, `fifo_resets` 0, `timestamp_reanchors` 0, `late` 1.
Konsolda FIFO kipinin kullanıldığı doğrulandı. Yapılmayanlar: test 15 dk değil 240 s sürdü; kısa
`record --imu-read-mode fifo` ile eksen/işaret karşılaştırması bu oturumda kayıtlı değil. Bu test sırasında öz-test
uyarımı henüz yalnızca `poll` kipinde çalışıyordu; FIFO desteği sonradan eklendi ve aynı gün demo çekiminde kartta
çalıştı (§3b "Öz-test"). Önceki demo videosu (2026-12-14) bu FIFO çekimiydi (609 pencerede geçersiz 0; `poll` kipli ilk
çekimde 236); teslim videosu v2 (2026-12-18) de FIFO açıkça seçilerek çekildi (562 pencerede geçersiz 0;
`benchmarks/o1_2026-12-18/OZET.md`). Sonuç tek oturumluk olduğu ve 15 dk FIFO testi yapılmadığı için o gün varsayılan `fifo` yapılmadı, `poll`
kaldı. 2026-12-18'de, 2026-12-17 oturumundaki yoklama kipi bulgularından sonra varsayılan `fifo` yapıldı
([ADR-0034](adr/0034-fifo-default-read-mode.md)); kart kabul protokolü aynı gün KALDI ve varsayılan `poll`'a geri
alındı (yukarıdaki not).

S6 kart kontrol listesi (`fifo` kipinin DS-000189'a karşı yeniden doğrulanmamış varsayımları; kartta takılma
ya da hiza sorunu görülürse ilk bakılacak yerler):

- **Çerçeve boyutu 12 bayt** (yalnızca ivme + jiroskop, sıcaklık yok, yardımcı I2C yok). Kartta
  `SensorError: ... drains without a sample` ya da sürekli `fifo_reset = "misaligned"` görülürse ilk şüpheli
  budur: `FIFO_COUNT` art arda okunup artışın 12'nin katı olup olmadığına bakılmalı.
- **`FIFO_RST` bırakma değeri:** sürücü `0x1F` yazıp `0x00` ile bırakıyor. InvenSense başvuru sürücüsünün
  yalnız FIFO 0'ı ayakta tutacak biçimde `0x1E` ile bıraktığı belirtiliyor; `0x00` büyük olasılıkla
  zararsızdır ama FIFO dolmazsa (`not filling`) `0x1E` denenmeli.
- **`FIFO_MODE = 0x1F`** (anlık görüntü kipi): taşma davranışı (`INT_STATUS_2` biti, sayı ≥ 512) kartta
  kısa bir bilinçli duraklatmayla gözlenmeli.

## 4. Örnekleme hızı

DLPF etkinken `ODR = 1125 / (1 + div)` Hz.

| div | ODR | Not |
|---|---|---|
| 10 | 102,27 Hz | Yalnızca 100 Hz ablasyon modeli için |
| 2 | **375,0 Hz** | **Sürücü varsayılanı ve seçilen model**: 375 Hz modelle birebir; `divider_for_rate(375)` → 2 |

`odr_hz(2)` = 375.0 (komut: `PYTHONPATH=src python -c "from tiny_aero.sensors.icm20948_spi import odr_hz; print(odr_hz(2))"`).
Seçilen model 375 Hz'dir; `live` komutu bölücüyü `manifest.sample_rate_hz` değerinden türetir
(`divider_for_rate`) ve elde edilen ODR modelden %1'den fazla farklıysa uyarı basar (`cli.py`, `cmd_live`).

SPI yükü (hesap): 375 Hz'de örnek başına 15 baytlık okuma (1 adres + 14 veri) 1 MHz'de 120 µs veri yolu
süresidir; 2,67 ms periyoda göre küçüktür. Python ioctl ek yükü ve kullanıcı alanı zamanlama titreşimi
gerçek O1'de ölçüldü (2026-12-11, `benchmarks/o1_2026-12-11/`): 3 s ham okumada 1125 örnek, 375,0 Hz, 0 kayıp, örnek
aralığı medyan 2,67 ms, en çok 3,78 ms. 15 dakikalık TIDL testinde ise etkin hız 372,0 Hz'e indi (~%0,8 örnek kaçtı)
ve pencerelerin %2,4'ü `timestamp_gap` ile geçersiz sayıldı: zamanlayıcıyla yoklama, Linux süreci kısa süre
beklettiğinde örnek kaçırıyor (2026-12-17'de 45,9 dk'da %4,0). Düzeltme ICM-20948 donanım FIFO'su ile okumadır: `fifo` kipi
isteğe bağlıdır (`--imu-read-mode fifo`; ADR-0034 ile 2026-12-18'de bir gün varsayılandı, kabul protokolü KALDI) ve 2026-12-14'te kartta 240 s'de, 2026-12-18'de 30 dk'da 0 geçersiz pencere verdi (§3b, S6; [`LIMITATIONS.md`](LIMITATIONS.md) md. 28). Gerekirse saat 7 MHz'e kadar artırılabilir.

## 5. Filtre ve ölçek seçimi (eğitim verisini taklit)

UAV-FD kaydı ArduPilot'un kart üstü filtrelerinden geçmiştir: `INS_ACCEL_FILTER` 20 Hz,
`INS_GYRO_FILTER` 46 Hz. ICM-20948'in en yakın DLPF ayarları (veri sayfası, 3 dB bant genişliği):

| Sensör | Önerilen DLPFCFG | 3 dB bant | Eğitim verisindeki filtre | Sürücü varsayılanı |
|---|---|---|---|---|
| İvme | **4** | 23,9 Hz | 20 Hz | 4 (23,9 Hz) |
| Jiroskop | **3** | 51,2 Hz | 46 Hz | 3 (51,2 Hz) |

Sürücü varsayılanı (`Icm20948Config()`) bu yapılandırmadır:

```python
Icm20948Config(accel_fs_g=8, gyro_fs_dps=2000, accel_dlpf=4, gyro_dlpf=3, sample_rate_div=2)
```

Filtre türleri aynı değildir (ArduPilot 2. derece yazılım süzgeci, ICM-20948 donanım DLPF'si); bant genişliği
yakınlığı yalnızca birinci yaklaşıklıktır. Önemli risk: modelin en çok dayandığı ~100 Hz rotor bileşeni
([`EXPERIMENTS.md`](EXPERIMENTS.md)) hem 20 Hz eğitim süzgecinin hem 23,9 Hz ICM-20948 DLPF'sinin durdurma
bandındadır; bu bileşenin modele ulaşması filtrelerin sızıntısına bağlıdır ve iki zincirde farklı olabilir.
Kart üstündeki en büyük alan farkı riski budur; kartta doğrulanmadı (kart hareketsizdi). DLPF öykünmesinde
(ADR-0020 (f), kart ölçümü değil) mevcut ayar gerçek veri F1'ini yaklaşık 0,10 düşürüyor
([`LIMITATIONS.md`](LIMITATIONS.md) md. 8). Eğitim süzgecini yazılımda kopyalayan zincir (§5b) öykünmede bu kaybı
kapattı, ama 2026-12-15 kart denetimini geçmedi; varsayılan bu bölümdeki `dlpf` ayarıdır.

Tam ölçek: ±8 g / ±2000 °/s (O1 `imu` örneğiyle aynı). Hazırlanmış verideki en büyük mutlak değerler
(`np.abs(x).max()`, train/val/test, 100 ve 375 Hz): train ivme 1,25 g, jiroskop 109,6 °/s; yarı sentetik darbeli
pencerelerde ivme en çok 6,33 g, jiroskop en çok 173,9 °/s. İkisi de seçilen ölçeğin altındadır. Ölçek sınırı
(hesap): ±8 g → 7,9998 g, ±2000 °/s → 1998,0 °/s.

## 5b. Eğitim süzgecini kopyalayan zincir (ADR-0023; kart denetimini geçmedi)

> **Durum (2026-12-15):** kod, simülatör testleri ve öykünme hazır; O1 kart denetimi yapıldı ve ön kayıtlı kural
> 2'yi **geçmedi** (FIFO sıfırlamaları + okuma hatası, süreç CPU'su; aşağıda "Kart denetimi sonucu"). Varsayılan
> zincir `dlpf` (§5) kalır; `ardupilot-*` zincirleri isteğe bağlıdır
> ([ADR-0023](adr/0023-ardupilot-sensor-chain.md) kural 3). Bu sorunlara yönelik v2 uygulaması
> ([ADR-0027](adr/0027-sensor-chain-v2.md), aşağıda "v2") 2026-12-16 kart denetimini de geçmedi.

§5'teki risk, yonga DLPF'sinin eğitim süzgecinin yerini tutmamasıdır. Bunun yerine yonganın DLPF'si geniş tutulur
ve eğitim süzgeci yazılımda aynı tasarımla uygulanır. Bu tasarım ArduPilot `LowPassFilter2p`'dir: 2. derece
Butterworth, ön bükmeli çift doğrusal dönüşüm, ivme 20 Hz, jiroskop 46 Hz.

| `--sensor-chain` | Yonga (banka 2) | Yazılım | Çıkış | FIFO payı (42 çerçeve) |
|---|---|---|---|---|
| `dlpf` (varsayılan) | ACCEL_DLPFCFG 4, GYRO_DLPFCFG 3, bölücü 2; `poll` ya da `fifo` | yok | 375 Hz | 112 ms (`fifo`) |
| `ardupilot-1125` | DLPFCFG 7 (ivme 473 Hz, jiroskop 361,4 Hz), bölücü 0 (1125 Hz); yalnızca `fifo` | biquad 20/46 Hz, 1125 Hz'de; 3'te 1 tutulur | 375 Hz | 37 ms |
| `ardupilot-375` | DLPFCFG 2 (111,4 / 119,5 Hz), bölücü 2; yalnızca `fifo` | biquad 20/46 Hz, 375 Hz'de | 375 Hz | 112 ms |

Yazmaç değerleri (±8 g, ±2000 °/s): `ardupilot-1125` → `GYRO_CONFIG_1` 0x3F, `ACCEL_CONFIG` 0x3D,
`GYRO_SMPLRT_DIV` 0, `ACCEL_SMPLRT_DIV_2` 0. `ardupilot-375` → 0x17, 0x15, 2, 2 (simülatör yazmaç haritasında
testli).

**Seçim:** `live`, `learn`, `record` için `--sensor-chain`. Verilmezse `TINY_AERO_SENSOR_CHAIN` kullanılır; bu
değişken `serve` ve değiştirilmemiş betiklere de ulaşır. O da yoksa `dlpf`. Yazılım zincirleri FIFO kipini zorlar:
istenen `poll` uyarı satırıyla geçersiz sayılır. Zincirin çıkış hızı manifestteki 375 Hz'den %1'den fazla farklıysa
çalıştırma durur. Kaynak kimliği `icm20948-spi[+selftest]+chain-<ad>` olur. Pano izin listesi (`icm20948` öneki)
değişmez.

**Kod:** `src/tiny_aero/sensors/chain.py`
- `butter2_lowpass`: katsayılar `scipy.signal.butter` ile aynı.
- `ChainFilter`: 6 kanal, devrik doğrudan biçim II, saf Python.
- `SensorChainProvider`: canlı sağlayıcıyı sarar ve her FIFO boşaltmasını tek blok işler
  (`Icm20948Provider.buffered_samples`).

Kurallar:
- Süzgeç ilk örnekte kararlı hâlde başlar.
- FIFO sıfırlaması / kayıp çerçeve, 1,5 periyottan uzun zaman boşluğu ya da `valid == 0` örnek süzgeci ve seyreltme
  fazını yeniden başlatır (meta `chain_reset`). Ölü veri yolu çerçevesi süzgeç durumuna hiç girmez.
- İstisna: sürücünün `timestamp_reanchor` ile işaretlediği ileri zaman sıçraması, FIFO sıfırlaması ya da kayıp
  çerçeve yoksa boşluk sayılmaz. Bu yalnızca zaman çizelgesinin düzeltilmesidir; FIFO çerçeveleri kesintisizdir ve
  süzgeç çalışmaya devam eder. Simülatörde %4 yavaş bir yonga saatiyle (1080 Hz) bu düzeltme olmadan 20 s'de 64
  gereksiz yeniden başlatma oluyordu (test: `test_forward_timestamp_reanchor_does_not_restart_the_chain_on_simulator`).
- Yeniden başlatmalar nedenine göre sayılır ve `sensor_stats`'a girer: `chain_resets_gap`, `chain_resets_fifo_reset`,
  `chain_resets_invalid_sample`, `chain_reanchor_continued`, `chain_partial_dropped`, `startup_flushes`.
- Seyreltmede grubun **en yeni** örneği tutulur (zaman damgası ve öz-test etiketi onun). Geçerlilik grup içinde VE
  ile birleştirilir. Eski örneklerin işaretleri (FIFO sıfırlaması, doyma, ...) taşınır.
- Zaman damgaları süzgecin grup gecikmesi kadar düzeltilmez.

**1125 Hz FIFO payı:** 512 baytlık FIFO 1125 Hz'de yalnızca 37 ms tutar. Boşaltma her 8 çerçevede (7,1 ms) yapıldığı
için ana makine en çok ~30 ms bekletilebilir (375 Hz'de ~91 ms). Bu yüzden iki önlem eklendi:
- `cmd_live` kimlik kaydını sensörü açmadan önce hazırlar.
- Sürücü, ilk örnek teslim edilmeden önce dolan FIFO'yu bir kez boşaltır. Bu bir FIFO sıfırlaması sayılmaz, çünkü
  akıştan örnek kaybolmaz. İlk örnek `fifo_startup_flush` meta'sını taşır. Zincirli koşularda sayı `sensor_stats`
  içinde `startup_flushes` alanındadır ve kart kararında (`karar.json` → `candidate_rest.startup_flushes`) ayrıca
  yazılır. `dlpf` + `fifo` yolunda sayı yalnızca süreç içinde görünür (o yolun günlük biçimi değişmedi).
  İkinci taşma normal sıfırlamadır.

Mac'teki kuru çalıştırmalarda 1125 Hz zincirde akış sırasında FIFO sıfırlamaları görüldü. Bu makine başka işlerle
paylaşılıyordu ve simülatör okuma iş parçacığında çalışıyordu, bu yüzden bu bir kart ölçümü değildir. Yine de
1125 Hz zincirin asıl riski budur ve kart denetimi bunu ölçer.

**Öykünme sonucu** (`benchmarks/dogrulama_2026-12-16/dlpf_zincir.json`):
- Yöntem: ADR-0023 "yerine koyma" biçimi, yalnızca doğrulama bölmesi, dondurulmuş jüri modeli, CPU.
- Test uçuşlarına ve `test-seti/`'ne dokunulmadı.
- Birincil ölçü: gerçek veri F1, 2 sınıf görünümü. Zincirsiz referans **0,8938**, eşik 0,8738.

| Zincir | Gerçek veri F1 (2 sınıf) | 3 sınıf F1 | Kural 1 (≥ 0,8738) | Eğitim süzgecine göre kazanç, 100 Hz (ivme / jiroskop) |
|---|---|---|---|---|
| `dlpf`, yerine koyma (taban) | 0,7900 (ADR-0020 (f) ile aynı) | 0,8596 | (taban) | 1,428 / 1,229 |
| `ardupilot-1125` | **0,9031** | 0,9348 | **geçti** | 1,000 / 0,999 |
| `ardupilot-375` | 0,6204 | 0,7466 | geçmedi | 0,478 / 0,549 |

Okuma:
- Öykünmede `ardupilot-1125` zinciri **0,79 → 0,90** verdi. Yazılım süzgeci tasarım gereği eğitim süzgecidir, bu
  yüzden bu sonuç bir **tutarlılık denetimidir**; kart üstü doğruluk değildir.
- `ardupilot-375` beklenenden kötü çıktı ve ön kayıtlı kural gereği aday değildir. Nedeni analitik olarak
  görülüyor (sonuçtan sonra eklenen, ön kayıtta olmayan tanı): 375 Hz'deki çift doğrusal süzgeç Nyquist'e (187,5 Hz)
  yakın frekansları 1125 Hz tasarımından çok daha fazla bastırıyor. Kazanç ivmede 100 Hz'de 0,478, 150 Hz'de 0,089.
  Olası açıklama (ölçülmedi): model ~100 Hz rotor bileşeninin sızıntısını kullanıyorsa bu bastırma başarımı
  düşürür. Dolaylı destek: 100 Hz örneklemeyle (Nyquist 50 Hz) F1'in düşmesi ([`EXPERIMENTS.md`](EXPERIMENTS.md)
  E-RATE). Frekans bandı başına ablasyon yapılmadı.
- Bilgi amaçlı sentetik durgun kart testinde (yalnızca gürültü) üç zincirde de pencerelerin tamamı boşta kapısının
  altında kaldı.
- Sınırlama: UAV-FD 375 Hz civarında kaydedildi, bu yüzden ~187 Hz üstü içerik ve gerçek DLPF biçimi öykünmede yok.
  Eğitim süzgeci 1125 Hz'de modellendi; ArduPilot onu kendi örnekleme hızında çalıştırdı.

**Kart ölçüm planı** (tek 1 saatlik randevu, `sudo bash scripts/board_chain_check.sh`; tahmini 30–40 dk, TIDL açılışları dâhil). Önce her randevuda
`remote_session.sh --setup` çalıştırılır.
1. Öz-test basamak tepkisi: 3 zincir × ~12 s, 2 Hz kare dalga. 10–90 % yükselme süresi, analitik zincir modeliyle
   karşılaştırılır ("öz-test eyleyicisi dâhil tüm zincir").
2. Dinlenme, TIDL, `fifo`: `dlpf` 600 s (CPU referansı) ve `ardupilot-1125` 600 s. İki koşu aynı uzunluktadır,
   çünkü süreç CPU'su açılış maliyetini de içerir. Ölçülenler: geçersiz pencere, FIFO sıfırlaması / okuma hatası,
   etkin hız, boşta oranı, `ANOMALY` olayı, süreç CPU'su; bilgi için başlangıç boşaltması ve zincir yeniden
   başlatmaları.
3. `ardupilot-1125` ile 30 s öğrenme, ardından öz-test 8 Hz kare dalga (60 s): cihaz anomalisi gecikmesi ve
   dinlenmede yanlış bölüm. Kural `rehearsal_summary.py` çıkış 0'dır (her dilimde bölümün uyarım kapanınca bitmesi,
   arka uç, hata yok, sensör sorunu yok dâhil); çıkış kodu `selftest_<zincir>_rc.txt`'ye yazılır ve karar hem onu
   hem aynı ölçütü özet dosyası üzerinde yeniden denetler.
4. `ardupilot-375` dinlenme 180 s (bilgi amaçlı).
5. `board_chain_check.py verdict` → `karar.json`, ADR-0023 kural 2. Aday dinlenme koşusu 600 s'den (%1 pay)
   kısaysa karar geçmez. Ardından `OZET.md` ve `.tar.gz` paketi.

Kurallar: `/boot`'a ve imaja dokunulmaz. Uyarım kontrol dosyası ve arka plan süreçleri çıkışta temizlenir.
`--quick` kısa provadır ve karar vermez: `karar.json`'da `"quick": true` ve `"pass": false` yazar ve ayrı bir
klasöre (`sensor_chain_prova/`) yazılır. Hedef klasör doluysa `_2`, `_3` ekli yeni klasör açılır; iki oturumun
dosyaları karışmaz ve hiçbir dosya silinmez. `--dry-run` kart olmadan simülatörle provadır. Mac'te uçtan uca
çalıştırıldı, ama çıktısı repoya konmadı; kanıt sayılmaz.
Kart sonuçları `benchmarks/o1_<tarih>/sensor_chain/` altına yazılır (2026-12-15: `benchmarks/o1_2026-12-15/sensor_chain/`).
Varsayılan değişikliği yalnızca kural 2 geçerse ayrı commit'le yapılır; 2026-12-15 denetimi geçmedi, varsayılan `dlpf` değişmedi.

**Kart denetimi sonucu (2026-12-15, O1, kart hareketsiz; `benchmarks/o1_2026-12-15/sensor_chain/karar.json`,
`OZET.md`).** Aday `ardupilot-1125`, 600 s dinlenme, TIDL, `fifo`. **Kural 2 geçmedi; varsayılan `dlpf` kalır.**

| Denetim | Ölçülen | Sonuç |
|---|---|---|
| geçersiz pencere 0 | 0 / 7031 | geçti |
| `fifo_resets` 0 ve `read_errors` 0 | 3 sıfırlama, 1 okuma hatası (88 örnek düştü) | **kaldı** |
| etkin hız 375 Hz ± %1 | 376,68 Hz | geçti |
| boşta oranı ≥ 0,99 | 1,00 | geçti |
| `ANOMALY` olayı 0 | 0 | geçti |
| süreç CPU'su ≤ `dlpf` + 10 puan | %68,19 ↔ `dlpf` %31,55 (+36,6 puan) | **kaldı** |
| öz-test 8 Hz, `rehearsal_summary.py` çıkış 0 | 0 (her dilimde ~0,3 s içinde cihaz anomalisi) | geçti |

- Aynı oturumdaki `dlpf` referansında da 2 FIFO sıfırlaması ve 33 düşen örnek görüldü; uzaktan erişim kartında
  zamanlama sarsıntısı sıfır değil, 1125 Hz zincirde ise daha sık. Yukarıda öngörülen risk (37 ms FIFO payı) kartta
  da görüldü.
- Bilgi amaçlı `ardupilot-375` (180 s; kural 1'i geçmediği için aday değil): 0 sıfırlama, 0 okuma hatası, CPU %35,91.
- Basamak tepkisi (öz-test kenarı, ivme t50 medyanı, "öz-test eyleyicisi dâhil tüm zincir"): `dlpf` ~6,7 ms,
  `ardupilot-1125` ~12,1 ms, `ardupilot-375` ~13,6 ms.
- Öykünmedeki 0,79 → 0,9031 yalnızca öykünme içi tutarlılık denetimi olarak geçerlidir; kart üstü doğruluk ölçülmedi
  (etiketli titreşim yok).

**v2 (ADR-0027; kart denetimi 2026-12-16: geçmedi).** `ardupilot-1125` / `ardupilot-375` için isteğe bağlı
uygulama, `TINY_AERO_CHAIN_IMPL=v2` (varsayılan `v1` = yukarıdaki ADR-0023 kodu; varsayılan zincir yine `dlpf`):

- kaynaşık ham boşaltma yolu: sürücü bir boşaltmanın ham baytlarını tek parça verir; tek `struct.unpack`, ölçekleme +
  biquad + seyreltme tek döngüde; `SensorSample` yalnızca tutulan ya da işaretli çerçeveler için kurulur;
- hızlı boşaltma G/Ç'si: `INT_STATUS_2` + FIFO sayacı (+ gerekirse sıcaklık) tek `SPI_IOC_MESSAGE(n)` çağrısında,
  çerçeveler ikincisinde, yani boşaltma başına 4 yerine 2 `ioctl`; sıcaklık en çok saniyede bir;
- olay başına FIFO tanılaması (her iki uygulamada, `TINY_AERO_FIFO_EVENT_LOG=1`): her FIFO sıfırlaması ve okuma hatası
  için neden, FIFO sayacı, durum yazmacı ve önceki boşaltmadan beri geçen süre;
- ayarlar: `--spi-hz` ve `TINY_AERO_FIFO_DRAIN_SAMPLES` (1–12 çerçeve).

Kart dışı sonuç (`benchmarks/dogrulama_2026-12-16/zincir_v2/`): simülatörde v2 ve v1 birebir aynı çıkış (E1; bu yüzden
öykünme sonucu 0,9031 v2 için de geçerli); simülatörde Python CPU'su / giriş örneği v2/v1 0,403 (Mac) / 0,405 (ARM64
konteyner), simüle veri yolu dahil toplam iş parçacığı CPU'su oranı 0,654 / 0,681. Bunlar kart ölçümü değildir ve
kartın CPU'sunu öngörmez. Kart denetimi `sudo bash scripts/board_chain_v2_check.sh` (~29 dk): SPI 1/4/7 MHz ×
boşaltma 8/12 çerçeve ön koşusu, temiz ayarlar içinde CPU'su en düşük olanın seçimi, sonra 600 s `dlpf` referansı,
600 s v2 ve öz-test; karar ADR-0023 kural 2 eşikleriyle (değişmeden). Geçmeden varsayılan değişmez.

**ADR-0027 durumu: kart denetimi GEÇMEDİ (2026-12-16, [`benchmarks/o1_2026-12-16/zincir_v2/`](../benchmarks/o1_2026-12-16/zincir_v2/OZET.md)).**
Ön koşuda 2/6 ayar temizdi, seçilen SPI 1 MHz / boşaltma 12 (CPU %24,5). 600 s'de aday: 6 FIFO sıfırlaması (hepsi
`misaligned`: iki ardışık boşaltmada FIFO sayısı 12'nin katı değil, 286–298 bayt; boşaltmalar zamanında, 10,55–10,62 ms),
146 düşen örnek, 0 okuma hatası; süreç CPU'su %46,65 ↔ `dlpf` %30,83 (+15,82 puan > +10; sistem +13,29, kullanıcı
+2,54 puan); öz-test çıkış 3. `dlpf` referansında da 4 `misaligned` sıfırlama vardı (64 düşen örnek): FIFO çerçeve
hizası kaybı iki zincirde de görülüyor, nedeni belirlenmedi. Öz-testteki ve `dlpf`'deki tek okuma hatası, ilk
örnekten ≈ 0,34 s önce 512 baytı aşan (672 / 564; 12'nin tam katı) bir açılış FIFO sayısıdır: `_drain_fifo` bu
denetimi açılış boşaltması dalından önce yaptığı için okuma hatası sayılıyordu (2026-12-17'de kart dışında düzeltildi, §6d). Varsayılan
`dlpf` kalır, v2 isteğe bağlıdır.

## 6. Eksen ve yönelim

- Eğitim verisi ArduPilot gövde ekseni **FRD**'dedir (x ileri, y sağ, z aşağı). Ölçülen özgül kuvvet nedeniyle
  havada asılı durumda `az ≈ −g`'dir; train ortalaması `az = −9.738 m/s²` (100 Hz `norm_mean`).
- ICM-20948 kendi sağ el eksen takımındadır; O1 kartındaki montaj yönü (hangi eksen kartın hangi kenarına
  bakar, çip üst/alt yüzde mi) belgelenmemiştir. Kart düz ve yüzü yukarıdayken çipin z ekseni yukarı bakıyorsa
  durgunlukta `az ≈ +g` okunur; FRD'ye geçiş için en az x ekseni etrafında 180° dönüş, yani `(x, −y, −z)`,
  gerekir. **Bu bir varsayımdır.** Gerçek O1'de kart düz dururken `az = −9,71 m/s²` okundu, yani yerçekimi ekseninin
  işareti eğitim verisiyle aynı (`benchmarks/o1_2026-12-11/README.md` §4); x/y eşlemesi hareketle doğrulanmadı.
- Yapılacak: kartta 6 yönlü durağan ölçümle (her eksen sırasıyla +g/−g) 3×3 dönüşüm matrisi belirlenip
  sürücüde ivme ve jiroskoba aynı matris uygulanacak (şu an uygulanmıyor). Normalizasyon train ortalamasıyla
  yapıldığı için eksen işareti yanlışsa `az` kanalı ~2g kayar ve model girdisi dağılım dışına çıkar.
  Seçilen modelde ivme DC'si pencere içinde çıkarıldığı için (`manifest.accel_dc_removal`) bu kayma oluşmaz;
  dönüşüm matrisi (S3) yalnızca düzlem dışı montajda gerekir.
- Seçilen modelde düzlem içi dönüş + ters çevirme artırımı (`rotate_mode: yaw_flip`) ve ivme DC çıkarımı
  kullanıldı ([ADR-0007](adr/0007-mounting-constrained-robustness.md)). Tam 3B rastgele dönüş artırması
  (`E07`, `E07dc`) doğrulama başarımını düşürdüğü için seçilmedi ([`EXPERIMENTS.md`](EXPERIMENTS.md)).
  Artırma yönelim farkına dayanıklılık sağlar; düzlem dışı montajda dönüşüm matrisinin yerini tutmaz.
- Ayrıca alan kayması vardır: eğitim verisi uçan bir hexarotordan, canlı veri masadaki/elle tutulan bir karttan
  gelir. Canlı demo sonuçları test seti metriğiyle karşılaştırılmaz.

## 6b. Öz-test uyarımı (uzaktan demo, ADR-0013)

Veri sayfası §4.13: öz-test tepkisi = öz-test açıkken çıkış − kapalıyken çıkış. Rev 1.3 metninde tepkinin
büyüklüğü verilmiyor; kartta `python -m tiny_aero selftest` ile ölçülür (`scripts/board_day.sh` adımı). Gerçek
O1'de ölçülen (2026-12-11): ivme 442,8 / 436,8 / 532,5 mg (x / y / z, gürültü std ~1,2 mg), jiroskop 111,2 / 130,8 /
150,7 dps (gürültü ~0,09 dps); simülatörün varsayılan 100 mg'ı gerçeğin ~4–5 katı altındaydı
(`benchmarks/o1_2026-12-11/oturum_olcumleri/selftest.json`).
`live --stimulus selftest|selftest-accel|selftest-gyro` her örnekten önce kontrol dosyasını (en çok 10 Hz)
okur ve bitleri yalnızca durum değiştiğinde yazar (bank 2 → yaz → bank 0). Kaynak kimliği
`icm20948-spi+selftest` olur, örneklerin `meta` alanında `stimulus` ve `stimulus_mode` taşınır. Bu kartın
hareketi değildir. Yukarıdaki akış `poll` kipidir; FIFO kipinde bitler boşaltmalar arasında yazılır ve etiketler
çerçeve zaman damgalarına göre verilir (§3b "Öz-test"; 2026-12-14 demo çekiminde kartta çalıştı).
`scripts/demo_remote.sh`, `TINY_AERO_IMU_READ_MODE` tanımlıysa onu öğrenme ve canlı izlemeye
`--imu-read-mode` olarak geçirir ve `--prepare` değerini `--show`'a taşır; tanımlı değilse CLI varsayılanı (`poll`;
ADR-0034 KALDI) kullanılır. Demo çekimi `TINY_AERO_IMU_READ_MODE=fifo` ile hazırlanır (DEMO_GUIDE §0.3).
Simülatör: `training/sim_icm.py` (varsayılan büyüklükler), testler: `tests/test_stimulus.py`.

## 6c. Sensör sağlığı: arıza enjeksiyonu ve dinlenme tutarlılığı (ADR-0029, ADR-0030; kart dışı)

Sensör arızaları modelde değil, kural tabanlı doğrulayıcıda (`preprocessing.py`: `frozen_*`, `timestamp_gap`,
`saturation`), pencereleyicinin boşlukta tampon sıfırlamasında ve jiroskop sapma izleyicisinde (`health.py`,
`gyro_bias_drift`) yakalanır. İki ek araç bu katmanı sınar; ikisi de jüri yolunu ve varsayılanları değiştirmez:

- **Canlı arıza enjeksiyonu (ADR-0029).** `live --stimulus inject-freeze|inject-dropout|inject-saturate|inject-gyro-drift`
  gerçek örneklere okunduktan sonra yazılımda arıza ekler (`stimulus.py`, `InjectingProvider`); kontrol dosyasına
  `on <arıza>` (`bash scripts/stimulus.sh on freeze`) ile tek koşuda dört arıza uygulanabilir. Enjekte edilen her
  örnek **simülasyon verisidir**: kaynak `<sensör>+inject`, `meta["simule"]=True`, günlükte `simule` ve `fault`.
  Benzetilmiş ICM-20948 ile (gerçek IMU verisi kullanılmadı) benzeticide ön kayıtlı kapı geçti; ARM64 konteynerdeki gerçek zamanlı kuru çalıştırmada ana makine zamanlama
  boşlukları yüzünden kaldı; kartta koşulmadı (`scripts/board_sensor_fault_check.sh`, yoklama kipi). 2026-12-17 ek:
  kart koşusu O1'de yapıldı ve **KALDI**: K1, K2, K4 geçti (dört simüle arızanın dördü yakalandı, her birinden sonra
  normale dönüldü), K3 (dinlenmede yanlış sensör alarmı yok) `timestamp_gap` yüzünden kaldı (arızalardan önceki
  120 s'de 141 geçersiz pencere / 36 `SENSOR_INVALID` olayı, sonraki 120 s'de 27 / 7)
  ([`benchmarks/o1_2026-12-17/OZET.md`](../benchmarks/o1_2026-12-17/OZET.md), `sensor_ariza/`).
- **Dinlenme tutarlılık izleyicisi (ADR-0030).** `ConsistencyMonitor` (`health.py`), yalnızca geçerli ve dinlenme
  pencerelerinde yerçekimi normu, ivme ↔ jiroskop tutarsızlığı ve takılı eksen bayraklarını, kalıp sıcaklığı
  (`meta["temp_c"]`) varsa bias ↔ sıcaklık etiketini (yalnızca bilgi) üretir. `TINY_AERO_CONSISTENCY=1` ile açılır,
  **varsayılan kapalı**dır; açıkken `health` kaydına `consistency` bloğu ve `health_event` (`category: "consistency"`)
  eklenir. Ön kayıtlı sonucu olumsuzdur (kapsama koşulu); kart betiği `scripts/board_consistency_check.sh` koşulmadı.
  2026-12-17 ek: kart betiği O1'de koşuldu: 480 s dinlenme, 0 bayrak; yalnızca bilgi, karara girmez, ön kayıtlı
  olumsuz sonuç değişmez ([`benchmarks/o1_2026-12-17/OZET.md`](../benchmarks/o1_2026-12-17/OZET.md), `tutarlilik/`).

Sonuçlar ve sınırlar: [`BENCHMARKS.md`](BENCHMARKS.md) "Ön kayıtlı ek çalışmalar", [`LIMITATIONS.md`](LIMITATIONS.md)
md. 10 ve 14.

## 6d. Yük altında okuma: çekirdek sabitleme ve SCHED_FIFO (ADR-0031; ön kayıt, kart kararı 2026-12-16 EKSİK, 2026-12-17 yeniden koşu GEÇTİ)

Yük altında okuyucu iş parçacığı geç uyanırsa FIFO kipinde donanım FIFO'su taşar (FIFO sıfırlaması, kayıp örnek),
örnek çizelgesinde boşluk oluşur (`timestamp_gap`) ya da tüketici geride kalır. `live` bunun için isteğe bağlı
bayraklar alır (`src/tiny_aero/rt.py`); hiçbiri verilmezse davranış ve özet kaydı değişmez:

- `--cpu-affinity LİSTE` (ör. `3`): süreci çekirdeğe sabitler; model açılmadan ve okuyucu başlamadan önce uygulanır,
  o anda çalışan iş parçacıklarına da tek tek uygulanır (sayıları günlükte).
- `--rt-priority N` (1..99): `SCHED_FIFO`; N > 50 uyarı verir (PREEMPT_RT çekirdekte SPI kesme iş parçacığı 50'dedir).
  İzin yoksa (root değil) ya da platform desteklemiyorsa (macOS) koşu durmaz, `applied: false` ve neden kaydedilir.
- `--latency-stats`: pencere işleme gecikmesi p50/p99/max, `hop_ms`, son tarih kaçırma, kuyruk derinliği (yalnızca
  yeni özet anahtarları); `--resource-interval S`: S saniyede bir süreç / sistem CPU'su ve RSS.

Ön kayıtlı kart matrisi (`sudo bash scripts/board_rt_load_check.sh`, ~18–20 dk; FIFO kipi, {boşta, yük} × {tidl,
cpu} × {varsayılan, sabit + RT 50}, hücre başına 120 s; yük `scripts/cpu_load.py`, puanlama `scripts/rt_load_score.py`)
2026-12-16'da koşuldu ([`benchmarks/o1_2026-12-16/rt_yuk/`](../benchmarks/o1_2026-12-16/rt_yuk/OZET.md)): karar
**EKSİK**. TIDL'de R1–R4 geçti (yük altında RT: pencere gecikmesi p99 11,62 ms ↔ varsayılan 28,60 ms; e2e p99 33,58
↔ 49,43 ms; yük + RT hücrelerinde FIFO sıfırlaması 0); CPU'nun `yuk_cpu_varsayilan` hücresi geçersizdi. O hücrede
IMU baştan ≈ 2 kat çerçeve verdi (752,4 Hz, `timestamp_reanchors` 2790): sürücü, zaman çizelgesi saatin ilerisindeyken
boşaltma başına en çok yarım örnek aralığı geri çekildiği ve ODR'nin çok üstündeki çerçeve hızında hata vermediği
için zaman damgaları koşu sonunda ≈ 56 s ileri kaydı (son kaynak kaydında 52 s; donanım nedeni belirlenemedi). Özetteki
"e2e max 0,00" sayacın başlangıç değeriydi; `runtime.py` artık −∞'dan başlar ve negatif e2e değerlerini
`e2e_negative` olarak sayar. ARM64 Ubuntu 22.04 konteynerinde (simüle IMU, O1 değil) kuru çalıştırmada
sabitleme ve `SCHED_FIFO` uygulandı; bu, kart davranışı hakkında bir şey söylemez. RT varsayılan değildir ve sonuç ne
olursa olsun varsayılan olmaz ([`LIMITATIONS.md`](LIMITATIONS.md) md. 33).

**Sürücü düzeltmesi (2026-12-17, yalnızca kart dışı doğrulandı):** `_drain_fifo` artık çerçeve hızını iki tetikle denetler: (1) ≥ 2 s'lik kayan pencerede teslim edilen çerçeve hızı nominal ODR'nin 1,25 katını aşarsa, (2) zaman çizelgesi saatin 0,5 s'den (ya da 24 + boşaltma örnek aralığından, hangisi büyükse) fazla ilerisine geçerse. Karantina dışında ilk algılama için ayrıca kısa bir pencere vardır: ≥ 0,75 s'de hız nominalin 1,75 katını aşarsa. Hız pencereleri FIFO sıfırlamalarının üstünden sayılır: her boşaltma çerçevelerini önceki boşaltmadan (sıfırlamadan sonra: sıfırlamanın hemen öncesinden) beri geçen ana makine süresine ekler; açılıştan ve açılış boşaltmasından sonraki ilk boşaltma sayılmaz. Böylece ~0,2 s'de bir gelen taşma sıfırlamaları (yüklü ana makine + 2× FIFO; sıfırlama sonrası geri adım öncüyü de siler) pencerenin dolmasını engelleyemez. İkisi de sensör arızasıdır (`stats.rate_faults`; olay günlüğü kapalıyken de yazılan FIFO olayı `rate_fault`, o boşaltmanın FIFO sayısı, INT_STATUS_2 değeri ve önceki sayı okumasından beri geçen süreyle). Sürücü o boşaltmanın her çerçevesini geçersiz işaretler (`rate_fault`), FIFO'yu sıfırlar (`fifo_reset: rate_fault`, `fifo_resets` de artar) ve saate yeniden bağlanır. Ardından karantina gelir: her çerçeve geçersizdir (`rate_suspect`) ve saatin ilerisine kaçan zaman çizelgesi tek adımda saate döner (`timestamp_backstep`). Arızada hız pencereleri boşaltılır (sonraki karar yeni veriye dayanır). Karantina temiz bir 2 s hız penceresiyle (sıfırlamalar arasında da dolar) ya da 4 s boyunca arıza / geri adım olmadan biter; sonuncusu yalnızca neredeyse her boşaltma bir sıfırlamayla başladığında devreye girer. FIFO sıfırlamasının kendisi `rate_fault` sonrasında SPI hatası verirse neden `rate_fault` kalır, `fifo_resets` bir kez sayılır (hata `read_errors`'a yazılır).

Geri adım zaman damgalarını bilerek geriye götürür (zaman damgaları artık her zaman monoton değildir): `StreamWindower` ve CSV oynatma son zaman damgasındaki ya da gerisindeki örnekleri sessizce atar. Bu yüzden geri adımdan önceki en yeni zaman damgasıyla örtüşen boşaltmalar ve onu geçen ilk boşaltmanın tüm çerçeveleri de geçersiz işaretlenir (`backstep_overlap`): tüketicinin dikişte kabul ettiği çerçeveler iki zaman tabanını geçerli bir pencerede birleştirmez, pencere `sensor_flag_invalid` ile düşer. Simülatörde algılamadan sonraki 2× veriyi içeren hiçbir pencere geçerli değildir (0,55–3 s'lik geçici 2× ile `StreamWindower` + `check_window` üzerinden test edildi).

Yükseltme: arada temiz hız penceresi olmadan 3 arıza `SensorError` verir (koşu hata ile biter). Sıfırlamasız sürekli 2× hızda arızalar ≈ 0,55 s (öncü), ≈ 2,6 s ve ≈ 4,6 s'de (hız penceresi) gelir, koşu ≈ 4,6 s'de durur: karantinadaki geri adımlar öncünün yeniden birikmesini engellediği için 2. ve 3. arıza her sıfırlamadan sonra tam bir 2 s hız penceresi bekler (≈ 0,5 s + 2 × 2 s). Sık taşma sıfırlamalı sürekli 2× hızda (simülatör, 375 Hz, ortalama 0,2 / 0,3 / 0,5 / 1 s'de bir 60–150 ms'lik duraklama, her biri 5 tohum) ilk arıza 0,55–1,8 s'de gelir (kısa pencere ya da öncü), koşu 4,9–12,5 s'de `SensorError` ile durur (0,2 s aralıkta 9,5–12,5 s; sayılan süre duraklamaları içermediğinden 2 s'lik pencere daha geç dolar); algılamadan sonra geçerli pencere 0, algılamadan önce 4–13. Düzeltmeden önce aynı senaryoda 0,2–0,3 s aralıkta 60 s boyunca tek arıza vardı ve `SensorError` gelmedi. Öncü fark ≈ 0,5 s'yi geçmez (kartta ≈ 56 s idi).

Gerçek eşik: kalıcı ve ılımlı bir hız fazlalığında belirleyici olan 1,25 oranı değil öncü tetiğidir. Bu, sıfırlamalar seyrekken geçerlidir; sık FIFO taşma sıfırlamasında sıfırlama sonrası geri adım öncüyü sildiği için etkin eşik 1,25 oranıdır (simülatör: +%20 hızlı yonga, ≈ 0,2 s'de bir 60–150 ms duraklama, 60 s arızasız). Sınırlı geri çekme her boşaltmada en çok yarım örnek aralığı emer: boşaltma 8'de ≈ %6, boşaltma 12'de ≈ %4, yük altında boşaltmalar büyüdükçe daha az. Bunun üstündeki sabit fazlalıkta öncü birikir ve arıza verir (simülatör, 375 Hz, boşaltma 8: +%3 ve +%5 120 s boyunca arızasız; +%6,7 ilk arızayı ≈ 115 s'de, +%8 ≈ 28 s'de, +%20 ≈ 3,6 s'de verir). Bu aralıktaki (≈ %6 – %25) bir yongada her arızadan sonraki 2 s hız penceresi temiz olduğu için "arka arkaya" sayacı sıfırlanır; arıza, sıfırlama ve karantina döngüsü sonsuza dek sürmesin diye öncü arızaları ayrıca sayılır: 600 s içinde 3 öncü arızası da `SensorError` verir (+%8'de ≈ 87 s, +%20'de ≈ 15 s). "±%20 hızda arıza yok" yalnızca kayan pencere denetimi için doğrudur (testte öncü denetimi kapatılarak); sürücünün toleransı değildir.

Bilinen boşluklar: (a) ilk algılamadan önce teslim edilen veri (sıfırlamasız ≈ 0,5 s'lik öncü, simülatörde 375 Hz'de ≈ 11 pencere; sık sıfırlamada 0,55–1,8 s, 4–13 pencere) sonradan geçersiz sayılmaz, o pencereler geçerli kalır; (b) ≈ 0,5 s'den kısa bir 2× geçici hiç algılanmaz (0,3 s'lik 2×: `rate_faults` = 0, bu veriyi içeren pencereler geçerli); (c) geri adımla örtüşen örnekler tüketicide düşürülür (`StreamWindower.dropped`).

FIFO sıfırlamasından sonra zaman çizelgesi saatin 8 örnek aralığından fazla ilerisindeyse tek bir geri adımla saate döner (`timestamp_backstep`, saniye; `backstep_overlap` ile) ve kayıp örnekler saatten sayılır (eski `max()` sınırlaması 0 sayıyordu). Davranışın eskisiyle birebir aynı kaldığı aralık: nominal ve nominale yakın yongalar (≈ +%5'e (boşaltma 8) / ≈ +%4'e (boşaltma 12) kadar: sıfırlama anında öncü 8 aralığın altındadır; boşaltma 12'de +%5 öncü arızası verir). Sıfırlamalar arası hız sayımı da bu aralıkta çıktıyı değiştirmez: düzeltme öncesi sürücüyle 78 senaryoda (356–394 Hz ve 1080–1181 Hz, titreşim, duraklama, ~0,2–0,3 s'de bir taşma sıfırlaması, SPI içi gecikme, okuma hatası, yarım çerçeve, v1 / v2 zincir) özetler aynı, `rate_faults` 0. Daha hızlı bir yongada (simülatörde 400 Hz, +%6,7) sıradan bir taşma ya da okuma hatası sıfırlaması da geri adım atar; dikiş pencereleri geçersiz olur (eskiden zaman damgaları sıkıştırılıp sıfırlamanın üstünden birleştiriliyordu). İlk örnekten önce 512 baytı aşan FIFO sayısı artık okuma hatası değil, açılış boşaltmasıdır (`startup_flushes`). Nominal ve ≤ +%4 (371–390 Hz) akışlarda zaman damgaları, işaretler ve sayaçlar değişmedi (düzeltme öncesi sürücüden alınan 8 özetle birebir; `tests/test_fifo_rate_fault.py`). 2026-12-16 kararları ve dosyaları değişmez; düzeltme kartta henüz koşulmadı (yeniden koşu gerekir) (2026-12-18 ek: düzeltme 2026-12-17 yeniden koşusunda kartta çalıştı (`52240e5`); sekiz hücrenin hepsinde `rate_faults` 0, yani algılama kartta tetiklenmedi ve kartta doğrulanmadı; `benchmarks/o1_2026-12-17/rt_yuk/karar.json`).

## 7. Testler

`tests/test_sensors.py`, gerçek aygıt yerine yazmaç düzeyinde bir sahte ICM-20948 kullanır: ioctl numaraları
ve `spi_ioc_transfer` düzeni, başlatma sırası, FS/DLPF bitleri, bayat banka kurtarma, WHO_AM_I hatası,
büyük-endian ayrıştırma, birim dönüşümleri, doyma/ölü veri yolu işaretleme, mutlak son tarihli zamanlama,
gecikme/okuma hatası sayaçları, kapatma; ayrıca CSV oynatma ve sentetik sağlayıcılar.

FIFO kipi testleri (`test_fifo_*`): çerçeve ayrıştırma ve sayı yazmacı, yapılandırma sınırları, başlatma
yazmaçları, `poll` ile birebir aynı ölçekleme/işaret ve doyma/ölü veri yolu işaretleri, kilitli çipte tam
nominal aralık, nominalden sapan çip saatinin (371–379 Hz) sapma birikmeden izlenmesi, taşmada sıfırlama +
kayıp sayımı + doğrulayıcıda görünen boşluk, yalnız taşma bayrağı, FIFO derinliğinden kısa beklemede kayıpsızlık,
yarım çerçeve, hiza kaybı, aktarım boyu sınırı, okuma hatası ve kalıcı hata, olanaksız sayı ve dolmayan
FIFO, CLI/servis seçimi. `test_fifo_survives_host_jitter_that_makes_poll_mode_lose_samples`, ana makine
beklemelerini (ortalama 2 ms aşım, %1 olasılıkla 20–80 ms duraklama) simüle eder: aynı koşulda `poll`
örnek kaybeder ve `timestamp_gap` üretir, `fifo` kaybetmez. Bu bir simülasyondur, kart ölçümü değildir.

FIFO hız arızası testleri (`tests/test_fifo_rate_fault.py`, simülatör; §6d): nominal ve nominale yakın akışlar (375 / 371–390 Hz, titreşim, duraklama, hiza kaybı, hızlı boşaltma, ham burst, 1125 Hz) düzeltme öncesi sürücüyle birebir aynı (özet karşılaştırması); kalıcı 2× hız `SensorError` ve sınırlı öncü fark; geçici 2× hız yakalanır, sıfırlanır, saate döner; ~0,2 s'de bir taşma sıfırlamalı sürekli 2× (4 tohum) 2,5 s içinde algılanır, 20 s içinde `SensorError`, algılama sonrası geçerli pencere yok; aynı yükte nominal / +%5 yongada sık sıfırlamaya karşın arıza yok; `rate_fault` sonrası başarısız FIFO sıfırlamasında neden korunur, sıfırlama bir kez sayılır; 0,55–3 s'lik 2× `StreamWindower` + `check_window` üzerinden: algılama sonrası 2× veriyi içeren geçerli pencere yok; bilinen boşluklar (algılama öncesi veri geçerli kalır, 0,3 s'lik 2× algılanmaz) sabitlendi; kayan pencere hız denetimi tek başına (öncü denetimi kapalı) ±%20'de arıza vermez; öncü denetimi açıkken +%3 / +%5 arızasız, +%6,7 ≈ 115 s'de bir arıza, +%8 / +%20 tekrarlı öncü arızasıyla `SensorError`; arıza olayında FIFO sayısı / durum / boşaltma aralığı (olay günlüğü kapalıyken de); sık sıfırlamada karantinanın bitmesi; +%6,7 yongada sıradan sıfırlamanın geri adımı ve geçersiz dikiş; v1 / v2 zincir eşitliği; `sensor_stats_of`'ta `rate_faults`; sıfırlama sonrası geri adım ve kayıp sayımı; 512 bayt üstü açılış sayısının açılış boşaltması sayılması.

FIFO + öz-test testleri (`tests/test_fifo_selftest.py`, simülatör): yazmaç sırası (öz-test yazımı hiçbir
boşaltmanın içine girmez, FIFO sıfırlanmaz, bank 0'a dönülür, kapanışta temizlenir, eksen seçimi), etiketlerin
çerçevenin kendi örnek anındaki bitlerle eşleşmesi (çeşitli çip fazları ve 371–379 Hz; geçiş başına en çok 1
çerçeve fark), 20 Hz kare dalga kenarlarının boşaltma aralığına yuvarlanmaması, 5 ms darbe, güvenlik kapanışı,
yazma hatasında yeniden deneme, demo takviminde ana makine titreşimiyle geçersiz pencere olmaması ve FIFO
derinliğinden uzun duraklamanın hâlâ `timestamp_gap` vermesi. Simülatör (`record_frames=True`) her çerçevenin
yazıldığı andaki öz-test bitlerini kaydeder; bit yazımından önce vadesi gelen çerçeveler eski bitlerle yazılır.

Sensör zinciri testleri (`tests/test_sensor_chain.py`, ADR-0023; simülatör ve sentetik veri):
- katsayılar `scipy.signal.butter` ile aynı; rastgele blok bölmeleriyle akış süzme = tüm akışta `lfilter`;
- seyreltme fazı ve zaman damgaları; etiket, geçerlilik ve işaretlerin taşınması; FIFO sıfırlaması / boşluk /
  geçersiz örnekte yeniden başlama;
- simülatör yazmaç haritasında DLPF ve bölücü değerleri; 1125 Hz FIFO'da taşma yok (0–4 ms ana makine
  titreşimiyle de);
- FIFO derinliğinden uzun duraklama görünür boşluk verir; ilk okumadan önceki taşma bir kez boşaltılır;
- öz-test etiketleri zincirden geçer;
- öykünmedeki yazılım aşaması çalışma zamanı zinciriyle aynı; CLI seçimi ve hız denetimi;
- kart betiği yardımcıları: analitik yükselme süresi, kenar analizi, ön kayıtlı karar kuralı, CPU sarmalayıcı.

```bash
python -m pytest tests/test_sensors.py -q      # 2026-12-13: 84 passed
python -m pytest tests/test_sensor_chain.py -q # 2026-12-15: 35 passed
```

## 8. Açık işler

| No | İş | Ayrıntı |
|---|---|---|
| S1 | `cmd_live` ODR'yi manifestten almalı | **Tamamlandı** (`cli.py` `cmd_live`: `divider_for_rate(manifest.sample_rate_hz)`; DLPF sürücü varsayılanı 4/3) |
| S2 | Doğrulayıcı doyma eşiği | **Tamamlandı**: `ValidatorConfig.accel_limit` ±8 g × 0,995, `gyro_limit` ±2000 °/s × 0,995 (`preprocessing.py`) |
| S3 | Eksen dönüşüm matrisi | §6 |
| S4 | Kartta doğrulama | **Yapıldı (2026-12-11):** 375,0 Hz, 3 s'de 0 kayıp ve 0 okuma hatası, 25 s ve 15 dk canlı akış (`benchmarks/o1_2026-12-11/`). FIFO kipi 2026-12-14'te doğrulandı (S6). Açık: DLPF/eksen (§5, §6) |
| S5 | Root gereksinimi | **Kontrol edildi:** `/dev/spidev0.3` root:spi 660; oturumda root ile çalışıldı (`oturum_olcumleri/on_kontrol.txt`) |
| S6 | FIFO kipinin kartta doğrulanması | **Yapıldı (2026-12-14):** 240 s `live --imu-read-mode fifo`, geçersiz pencere 0 (`poll`: %2,4); §3b. 2026-12-18'de bir gün varsayılan `fifo` (ADR-0034); kart kabul protokolü KALDI, varsayılan `poll`; aynı gün 30 dk FIFO dinlenme 0 / 21.093 geçersiz pencere. FIFO + öz-test uyarımı 2026-12-14 demo çekiminde kartta çalıştı, 609 pencerede geçersiz 0 (tek oturum; §3b) |
| S7 | Eğitim süzgecini kopyalayan zincir (ADR-0023) | **Kart denetiminde olumsuz (2026-12-15):** kod, testler, öykünme (`ardupilot-1125` 0,79 → 0,90, kural 1'i geçti; `ardupilot-375` 0,62, geçmedi). O1 kart denetimi (`scripts/board_chain_check.sh`, §5b) kural 2'yi geçmedi: 3 FIFO sıfırlaması + 1 okuma hatası, süreç CPU'su `dlpf`'den 36,6 puan fazla. Varsayılan `dlpf` kalır; zincir isteğe bağlı |
| S8 | Sensör zinciri v2 (ADR-0027) | **Kart denetiminde olumsuz (2026-12-16):** kart dışı E1 geçti (simülatörde v1 ile birebir aynı çıkış); O1'de 600 s'de 6 FIFO sıfırlaması, süreç CPU'su `dlpf`'den 15,82 puan fazla, öz-test çıkış 3 (§5b "v2"). Varsayılan `dlpf` kalır; v2 isteğe bağlı |
| S9 | Sensör sağlığı katmanının kartta sınanması (ADR-0029, ADR-0030) | **Yalnızca kart dışı (2026-12-15):** §6c; 2026-12-16 kart oturumunda süre nedeniyle atlandı. **Açık:** `scripts/board_sensor_fault_check.sh` (~8 dk) ve isteğe bağlı `scripts/board_consistency_check.sh` (~9 dk, en çok 10) |
| S10 | Yük altında gerçek zamanlı okuma (ADR-0031) | **Kart kararı EKSİK (2026-12-16):** TIDL R1–R4 geçti, CPU'nun yük + varsayılan hücresi geçersiz (§6d). **Açık:** yeniden koşu `scripts/board_rt_load_check.sh` (~20 dk). S9 ve S10'un kart betikleri tek komutla: `sudo bash scripts/board_pending.sh --randevu-2saat --skip-chain-v2` (ADR-0029, ADR-0030, ADR-0031; ~35 dk, en çok ~45; ADR-0027 tek deneme kuralı gereği yeniden koşulmaz, betik onu varsayılan olarak atlar; mümkünse 2 saatlik randevu; bilgisayardan `bash scripts/wait_board_done.sh <ssh-hedefi>`; [`DEMO_GUIDE.md`](DEMO_GUIDE.md) §0.7) |
