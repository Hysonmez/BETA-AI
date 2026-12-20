# ADR-0027: Sensör zinciri v2, `ardupilot-1125` daha ucuz ve daha sağlam (ön kayıt)

- Durum: Kabul (ön kayıt); kart dışı E1 geçti, **kart denetimi 2026-12-16: GEÇMEDİ** ("Sonuç"), varsayılan `dlpf`. **Hiçbir profil ölçümü, kart dışı karşılaştırma ya da kart ölçümü yapılmadan önce
  yazıldı** (2026-12-15). "Karar" bölümü sonuçlar görüldükten sonra değiştirilmez; sapma olursa "Plandan sapmalar"
  bölümünde gerekçesiyle yazılır.
- İlgili: [ADR-0023](0023-ardupilot-sensor-chain.md) (eğitim süzgecini kopyalayan zincir; öykünme kural 1'i
  geçti, 2026-12-15 kart denetimi kural 2'yi **geçmedi**), [SENSOR_INTEGRATION.md](../SENSOR_INTEGRATION.md) §3b.
- Sonuç dosyaları: kart dışı `benchmarks/dogrulama_2026-12-16/zincir_v2/`; kart `benchmarks/o1_<tarih>/zincir_v2/`
  (`scripts/board_chain_v2_check.sh`). Mevcut sonuç dosyaları değiştirilmez.

## Bağlam

ADR-0023 kart denetiminde (`benchmarks/o1_2026-12-15/sensor_chain/karar.json`) aday `ardupilot-1125` iki koşulda
kaldı:

- süreç CPU'su %68,19 (kullanıcı 48,4 s/100 s, sistem 19,8 s/100 s), `dlpf` referansı %31,55 (+36,6 puan; sınır
  +10 puan);
- 600 s'de 3 FIFO sıfırlaması, 1 okuma hatası, 88 düşen örnek. Aynı oturumda `dlpf` referansında da 2 sıfırlama
  ve 33 düşen örnek vardı.

Kodun incelemesinde bulunan maliyetler (ölçülmedi, yalnızca okundu):

- SPI saati varsayılanı 1 MHz (`--spi-hz`, `cli.py`); kartın DTS sınırı ve veri sayfası (DS-000189 rev 1.3,
  "SPI Operating Frequency, All Registers Read/Write": 7 MHz ±%10) 7 MHz'e izin veriyor. 1 MHz'de 8 çerçevelik
  bir boşaltma (97 bayt) ~0,8 ms veri yolu süresi alıyor.
- Her FIFO boşaltması 4 ayrı `ioctl` yapıyor: `INT_STATUS_2`, FIFO sayacı, çerçeveler ve her boşaltmada sıcaklık.
  1125 Hz'de 8 çerçevede bir boşaltma = saniyede ~140 boşaltma = ~560 `ioctl`/s.
- Her çerçeve için `SensorSample`, meta sözlüğü, `_validity` içinde `any()` ve zincirde `dataclasses.replace`
  yapılıyor; oysa 3 örnekten 2'si seyreltmede atılıyor. Her `ioctl` için yeni `ctypes` tamponları kuruluyor.
- Günlüklerde yalnızca sayaçlar var; bir FIFO sıfırlamasının ya da okuma hatasının nedeni, o anki FIFO sayacı ve
  zamanı kaydedilmiyor.

**FIFO boyutu.** DS-000189 rev 1.3 §4.16: FIFO 512 bayttır ("FIFO size will vary depending on DMP feature-set").
`FIFO_COUNTH` 5 bit (13 bitlik sayaç) taşısa da rev 1.3 yazmaç haritasında FIFO boyutunu seçen bir yazmaç
(`FIFO_SIZE_0`) **belgelenmemiştir**. Daha büyük FIFO doğrulanamadığı için bu çalışma ona dayanmaz; FIFO 512 bayt
(1125 Hz'de 42 çerçeve = 37 ms) kabul edilir.

## Karar (protokol, değiştirilmez)

### Ne değişir (v2), ne değişmez

v2 yalnızca `ardupilot-1125` / `ardupilot-375` zincirleri için **isteğe bağlı** bir uygulamadır
(`$TINY_AERO_CHAIN_IMPL=v2`; varsayılan `v1` = ADR-0023 kodu). İçeriği:

1. **Kaynaşık hızlı yol** (`sensors/chain.py`): sürücü bir boşaltmanın ham baytlarını tek parça verir; tek bir
   `struct.unpack` ile çözülür, ölçekleme + biquad + seyreltme tek döngüde yapılır. `SensorSample` ve meta
   yalnızca **tutulan** (her 3'üncü) çıkış için ya da işaretli çerçeve için (FIFO sıfırlaması/kayıp, zaman damgası
   düzeltmesi, doyma, ölü veri yolu, zaman boşluğu) kurulur. İşaretli çerçeveler v1'in `ChainFilter.push`
   yolundan geçer; durum ortaktır.
2. **Hızlı boşaltma G/Ç'si** (`Icm20948Config.fifo_fast`, yalnızca v2 açar): `INT_STATUS_2` + FIFO sayacı (+
   gerekirse sıcaklık) tek `SPI_IOC_MESSAGE(n)` çağrısında (ayrı CS çevrimli aktarımlar), çerçeveler ikinci
   çağrıda → boşaltma başına 2 `ioctl`. Sıcaklık en çok saniyede bir okunur (arada son değer kullanılır).
   `ctypes` tamponları yeniden kullanılır.
3. **Olay günlüğü** (her iki uygulamada, yalnızca `$TINY_AERO_FIFO_EVENT_LOG=1` ile): her FIFO sıfırlaması ve
   okuma hatası için stderr'e bir satır: neden, FIFO sayacı, durum yazmacı, önceki boşaltmadan beri geçen süre.
   Örnekleri değiştirmez.
4. **Ayarlar** (yalnızca zincirde): SPI saati (`--spi-hz`, var olan seçenek) ve boşaltma aralığı
   (`$TINY_AERO_FIFO_DRAIN_SAMPLES`, 1–12 çerçeve). İsteğe bağlı `$TINY_AERO_SWITCH_INTERVAL_MS`
   (`sys.setswitchinterval`) eklenir ama **karar koşusunda kullanılmaz** (Python varsayılanı kalır).

Değişmeyenler: varsayılan zincir `dlpf`; `dlpf` + `poll` ve `dlpf` + `fifo` yollarının davranışı (mevcut testler
değişmeden geçmeli, ek regresyon testleri yazılır); `model/`, `test-seti/`, `degerlendir.sh`; ADR-0023 kural 2
eşikleri. Test seti hiçbir adımda kullanılmaz.

### Kart dışı koşul (kart oturumundan önce, kapı)

**E1, bit eşitliği.** Simülatörde (`SimIcm20948`, `SimClock`) aynı tohumla v2 zinciri (hızlı boşaltma + kaynaşık
yol) ile v1 zinciri (ADR-0023 sürücüsü + `ChainFilter`) aynı çıkışı vermelidir: her çıkış örneğinde 6 eksen değeri
**en çok 1e-12** farklı (hedef: birebir aynı), zaman damgası, `valid`, `seq`, `source` ve meta birebir aynı; sarıcı
ve sürücü sayaçları (`sensor_stats`) aynı. Durumlar: 3 tohum × 20 s dinlenme (1125 Hz), öz-test kare dalgası, ve
hata enjeksiyonları (yarım yazılmış çerçeve, okuma hatası, taşma / FIFO sıfırlaması, doyan ve ölü çerçeveler,
zaman boşluğu). Ayrıca `ChainFilter` düzeyinde rastgele işaretli akışlarda kaynaşık döngü = `push` döngüsü.
E1 geçmezse kart oturumu yapılmaz. E1 geçerse ADR-0023 öykünme kural 1 sonucu (0,9031) v2 için de geçerlidir
(aynı sayısal çıkış).

**E2, profil (bilgi amaçlı, karara girmez, kart ölçümü değildir).** `scripts/chain_v2_profile.py`: simülatörde
`SimClock` ile 60 s'lik çip zamanı (67.500 giriş örneği), v1 ve v2 sırayla, 5 tekrar, ortanca. Ölçüler: giriş
örneği başına Python CPU süresi (µs; `time.process_time`, simüle veri yolunun kendi süresi çıkarılarak), giriş
örneği başına SPI aktarımı ve `ioctl` sayısı (sayaç). İki ortamda: geliştirme Mac'i ve ARM64 konteyner
(Neoverse-N1, `tiny-aero-arm64:ubuntu2204`, `--network none`). Ayrıca konteynerde kart betiğinin kuru çalıştırması.

### Kart protokolü (`scripts/board_chain_v2_check.sh`, tek oturum, ≤ 45 dk)

Kart masada hareketsiz; TIDL; FIFO okuma; tüm koşularda `TINY_AERO_FIFO_EVENT_LOG=1`.

**A. Ön koşu (ayar seçimi, ~5 dk).** Zincir `ardupilot-1125` v2, model yüklenmez (yalnızca sensör + zincir), her
ayar ayrı süreçte 40 s. Izgara, bu sırayla:

| SPI saati | Boşaltma aralığı (çerçeve) |
|---|---|
| 1 MHz, 4 MHz, 7 MHz | 8 (7,1 ms; ADR-0023 ile aynı), 12 (10,7 ms) |

Her ayar için: süreç CPU'su (kullanıcı + sistem / duvar saati, okuma döngüsü boyunca, açılış hariç),
`fifo_resets`, `read_errors`, `dropped`, çıkış hızı, `bus_suspect` ve `saturated` örnek sayısı, ortalama |a|.

- **Temiz ayar:** `fifo_resets` 0, `read_errors` 0, `dropped` 0, çıkış hızı 375 Hz ± %1, `bus_suspect` 0,
  `saturated` 0, ortalama |a| ∈ [9,0; 10,6] m/s² (yerçekimi akla yatkınlığı: yüksek SPI saatinde bozuk veriyi
  yakalar).
- **Seçim kuralı:** temiz ayarlar içinde CPU'su en düşük olan; CPU'su bu en düşük değerden en çok **1,0 puan**
  yüksek olanlar eşit sayılır ve eşitler arasında önce **düşük SPI saati**, sonra **8 çerçeve** seçilir. Temiz ayar
  yoksa: (sıfırlama + okuma hatası + `bus_suspect`) toplamı en küçük olan, eşitlikte en düşük CPU; bu durum
  `karar.json`'a "temiz ayar yok" diye yazılır.

**B. Referans:** `dlpf`, 600 s dinlenme, ADR-0023 ile aynı komut (FIFO, SPI 1 MHz, boşaltma 8).

**C. Aday:** `ardupilot-1125` **v2**, seçilen SPI saati ve boşaltma aralığı, 600 s dinlenme.

**D. Öz-test:** aday ayarlarla öğren (30 s) + 8 Hz kare dalga, ADR-0023 ile aynı zaman çizelgesi.

**Karar kuralı (ADR-0023 kural 2, eşikler değişmeden):** aday koşusunda geçersiz pencere 0; `fifo_resets` 0 ve
`read_errors` 0; etkin hız 375 Hz ± %1; boşta oranı ≥ 0,99; `ANOMALY` olayı 0; süreç CPU'su aynı oturumdaki `dlpf`
koşusundan en çok **10 puan** fazla; koşu ≥ 600 s (−%1); öz-test `rehearsal_summary.py` çıkış 0. Değerlendirme
`scripts/board_chain_check.py`'nin `judge` işleviyle yapılır. Ek koşullar: koşu gerçekten kartta (`dryrun-sim:`
değil), kısa prova değil ve aday koşusunun `sensor_stats`'ında v2 ve seçilen ayarlar görülüyor.

**Benimseme.** Kural 1 (öykünme) ADR-0023'te geçti; E1 bunu v2'ye taşır. Kural 2 bu oturumda geçerse
`ardupilot-1125` v2 (seçilen ayarlarla) canlı varsayılan zincir **olabilir**; bu değişiklik sonuçlar yazıldıktan
sonra ayrı bir commit'le yapılır (ADR-0023 kural 3). Geçmezse varsayılan `dlpf` kalır ve v2 isteğe bağlı durur.
Kart ölçümü yapılmadan hiçbir şey değişmez.

**Tek deneme.** Bir oturum karar üretirse sonucu geçerlidir; aynı protokolle ikinci bir oturum "iyi sonucu seçmek"
için yapılmaz. Bağlantı kopması gibi nedenlerle karar üretmeyen bir oturum yeniden başlatılabilir; bu,
"Plandan sapmalar"a yazılır. Başka ayarlarla yeni bir deneme yeni ön kayıt ister.

### Bilgi amaçlı (karara girmez)

- FIFO olaylarının nedenleri ve önceki boşaltmadan beri geçen süre (konsol çıktısından sayılır); `dlpf` referansı
  için de.
- Ön koşudaki CPU, SPI saati ve boşaltma aralığına göre.

## Sonuç

### Kart dışı (2026-12-15; `benchmarks/dogrulama_2026-12-16/zincir_v2/`, kart ölçümü değildir)

Kod commit'i `e5215cf` (ön kayıt `b4fd77d`'den sonra). Test seti kullanılmadı; `model/`, `test-seti/`,
`degerlendir.sh` ve varsayılan zincir değişmedi.

- **E1 (kapı): geçti.** v2 ve v1 simülatörde **birebir aynı** çıkışı verdi (eksen değerlerinde fark 0, zaman
  damgası, `valid`, `seq`, `source`, meta ve tüm sayaçlar aynı). Ön kayıttaki tüm durumlar kapsandı: 3 tohum × 20 s
  dinlenme, ana makine gecikmesi + duraklama (taşma / sıfırlama), okuma hatası, yarım yazılmış çerçeve, hiza kayması,
  doyan ve ölü çerçeveler, %4 yavaş yonga, öz-test 8 Hz, boşaltma 4 / 12, olay günlüğü; ayrıca `push_burst` =
  `push` döngüsü (`e1_testleri.txt`, 26/26). ARM64 konteynerde profil betiğinin hızlı denetimi de 5/5 aynı. Bu
  yüzden ADR-0023 öykünme kural 1 sonucu (0,9031) v2 için de geçerlidir. Kapsam sınırı: meta eşitliği
  simülatörde geçerlidir, çünkü orada `TEMP_OUT` hep 0 okunur (sıcaklık sabit) ve `SimClock` aktarım sırasında
  ilerlemez. Kartta v2'nin `temp_c` değeri en çok saniyede bir yenilenir ve çerçevelerden önce okunur (v1 her
  boşaltmada çerçevelerden sonra okur), bu yüzden meta farklı olabilir; sayım okumasının zaman penceresi (t_a..t_b)
  de v2'de durum + sayım (+ sıcaklık) aktarımını kapsadığı için biraz daha geniştir. `temp_c`'yi aşağı akışta okuyan
  yoktur ve saniyede bir sıcaklık okuması ön kayıtta yazılıydı.
- **E2 (bilgi amaçlı):** giriş örneği başına Python CPU'su (simüle veri yolu hariç), 5 tekrarın ortancası:

  | Ortam | v1 | v2 | v2 / v1 | v2 / v1, veri yolu dahil |
  |---|---|---|---|---|
  | Geliştirme Mac'i (arm64) | 7,69 µs | 3,10 µs | 0,403 | 0,654 |
  | ARM64 konteyner (Neoverse-N1) | 14,92 µs | 6,04 µs | 0,405 | 0,681 |

  Son sütun, okuma döngüsü iş parçacığının toplam CPU'sudur (simüle veri yolunun, yani `SimIcm20948`'in içinde
  geçen süre dahil; `cpu_total_us_per_input`). Çıkarılan kısım simülatörün kendi maliyetidir; kartta onun yerine
  `SpidevTransport` (ctypes tamponları, `ioctl` çağrıları) ve çekirdek süresi vardır. v2'nin kartta azalttığı işin
  bir kısmı (yeniden kullanılan ctypes tamponları, Python'dan daha az `ioctl`) tam bu kısımdadır; bu yüzden iki
  oran da kartı öngörmez.

  `ioctl` / giriş örneği 0,500 → 0,250 (boşaltma başına 4 → 2), SPI aktarımı / giriş örneği 0,500 → 0,376.
  Kartın spidev sistem süresi ve SPI saatinin etkisi bu ölçümde yoktur.
- **Kuru çalıştırma:** `scripts/board_chain_v2_check.sh --dry-run` ARM64 konteynerde (`--network none`) uçtan uca
  çalıştı; bütün adımlar "tamam", karar beklendiği gibi "kart ölçümü değil, geçersiz" (`kuru_calistirma_arm64/`).

### Sonuç (2026-12-16 kart)

**GEÇMEDİ.** Gerçek O1, kart hareketsiz, kod `b42e3d1`, `scripts/board_chain_v2_check.sh` (26 dk);
kanıt [`benchmarks/o1_2026-12-16/zincir_v2/`](../../benchmarks/o1_2026-12-16/zincir_v2/OZET.md), özet
[`benchmarks/o1_2026-12-16/OZET.md`](../../benchmarks/o1_2026-12-16/OZET.md). Kural değiştirilmedi.

- Ön koşu: 6 ayardan 2'si temiz; seçim kuralı SPI 1 MHz, boşaltma 12 çerçeveyi seçti (CPU %24,5).
- Aday `ardupilot-1125` v2, 600 s dinlenme: geçersiz pencere 0, hız 376,44 Hz, boşta oranı 1,0, `ANOMALY` 0; ama
  **6 FIFO sıfırlaması** (hepsi `misaligned`, 146 düşen örnek, 0 okuma hatası) → `fifo_resets` 0 koşulu kaldı.
- Süreç CPU'su: aday **%46,65** ↔ aynı oturumdaki `dlpf` %30,83 = **+15,82 puan** (sınır +10) → kaldı. Farkın
  +13,29 puanı sistem (çekirdek, spidev), +2,54 puanı kullanıcı süresi. v1'de (2026-12-15) fark +36,64 puandı.
- Öz-test: `rehearsal_summary.py` çıkış **3** (`read_errors=1`) → kaldı. İki 8 Hz bölümü 0,295 / 0,276 s'de
  algılandı, dinlenmede yanlış bölüm 0.

Bilgi (karara girmez): öz-testteki ve `dlpf` referansındaki tek okuma hatası, ilk örnekten ≈ 0,34 s önceki bir
açılış olayıdır (FIFO sayısı 672 / 564 bayt > 512, 0 düşen örnek); sürücü bunu açılış boşaltması yerine okuma
hatası sayıyor (sınıflandırma kusuru, düzeltilmedi). `misaligned` sıfırlamaları `dlpf` referansında da var (bu
oturumda 4; neden yalnızca bu oturum için FIFO olay günlüğüyle doğrulandı; 2026-12-15'te `dlpf`'de 2 sıfırlama vardı,
nedeni kaydedilmedi): v2'ye özgü değil, büyük olasılıkla kart/sürücü düzeyinde bir FIFO hizalama sorunu. Bunlar kararı
değiştirmez; CPU ve aday sıfırlama koşulları bağımsız olarak kalıyor.

Not (2026-12-17, karar ve kurallar değişmedi): bu oturumda bulunan sürücü kusurları kart dışında düzeltildi ([SENSOR_INTEGRATION.md](../SENSOR_INTEGRATION.md) §6d). 512 bayt üstü açılış FIFO sayısı artık açılış boşaltması sayılır (`startup_flushes`), okuma hatası değil. Bu, ADR-0027 kuralını ve 2026-12-16 kararını (GEÇMEDİ) değiştirmez; tek deneme kuralı geçerlidir. Kartta henüz koşulmadı.

Sonuç: varsayılan zincir **`dlpf` kalır**; v2 isteğe bağlı durur (`TINY_AERO_CHAIN_IMPL=v2`). Tek deneme kuralı
gereği yeniden koşulmaz; başka ayarlarla bir deneme (ör. FIFO hizalama sorununa ya da 1125 Hz'deki çekirdek CPU
maliyetine yönelik) yeni ön kayıt ister.

## Plandan sapmalar

- **E2 CPU ölçüsü:** ön kayıtta `time.process_time` yazıyordu. İlk denemede (sonuç dosyası yazılmadan) Mac'te
  `process_time` duvar saatinin ~6 katını gösterdi: süreçteki başka iş parçacıklarının CPU'sunu da sayıyor. Ölçü, okuma
  döngüsünü çalıştıran iş parçacığının CPU süresi (`time.thread_time`) olarak değiştirildi; yöntem ve sayı türü
  (giriş örneği başına µs, simüle veri yolu hariç) aynı kaldı. Rapor edilen tüm sayılar `thread_time` ile ölçüldü.
- **E1 ARM64'te:** konteyner imajında pytest yok; E1 testleri Mac'te çalıştı, ARM64'te yalnızca profil betiğinin
  v1/v2 çıkış karşılaştırması yapıldı (5/5 aynı).
- **Kuru çalıştırmada SPI etiketi:** Mac'teki ilk kuru çalıştırmada simüle sürücü `--spi-hz` değerini taşımadığı
  için `sensor_stats.spi_hz` hep 1 MHz görünüyordu ve "seçilen ayar kullanıldı" denetimi yanlışlıkla kalıyordu. Kuru
  çalıştırma yolu artık istenen değeri etiket olarak taşır (simülatörde SPI saati yoktur); kart yolu değişmedi. Aynı
  ilk deneme, tam test takımı aynı anda koşarken yapıldı ve öz-test adımında FIFO taşmaları gördü; bu deneme sonuç
  sayılmadı, kuru çalıştırma kanıtı ARM64 konteyner koşusudur.
- **İnceleme sonrası eklemeler (kural değişmedi):** (1) `board_chain_v2_check.py choose`, ön kayıttaki 6 noktalı
  ızgarada sonucu olmayan (çöken ya da CPU değeri olmayan) ayarları `secim.json` içinde `grid_missing` olarak listeler
  ve `prerun_grid_complete` yazar; böyle bir ayar zaten seçilemez, yani temiz sayılmaz. Aynı alan `karar.json`'a
  yalnızca bilgi olarak geçer; ön kayıt bunu koşul yapmadığı için geçme kuralının dışındadır. (2)
  `chain_v2_profile.py` artık `--git-commit` (ya da `TINY_AERO_GIT_COMMIT`) ile commit'i ve her durumda
  `src/` ağacının SHA-256 özetini (`src_tree_sha256`) dosyaya yazar. Mevcut `profil_arm64.json` bu değişiklikten
  önce üretildi ve `git_commit` "unknown" taşır; yeniden üretilmedi.
