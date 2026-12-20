# Kart oturumu ölçümleri (2026-12-16, dördüncü O1 oturumu)

Gerçek T3 Gemstone O1 (TI AM67A, TIDL C7x), ICM-20948 IMU, kart masada hareketsiz. Kodun commit'i `b42e3d1`
(her alt klasörün `ortam.txt` / `ozet.json` kaydında). Kurulum `remote_session.sh --setup` ile yapıldı: ilk denemede
TIDL hızlandırıcı çekirdekleri çevrimdışıydı (`bekleyen/setup_a.log`), bir yeniden başlatmadan sonra `HAZIR`
(`bekleyen/setup_b.log`). Test setine yalnızca resmî `calistir.py` erişti; başka hiçbir adım test verisi okumadı.
Gizlilik: kartın ana makine adı `<kaldirildi>` yapıldı, mutlak kart yolları depo göreli yollara çevrildi
(ölçüm değerleri değişmedi).

| Adım | Klasör | Ön kayıt | Sonuç |
|---|---|---|---|
| Resmî jüri koşusu (`olcum/calistir.py --takim 0rce`) + ADR-0032 karşılaştırıcısı | [`resmi_calistir/`](resmi_calistir/) | — | **basarili**, macro F1 0,949904 (TIDL); **AYNI** (480/480) |
| Sensör zinciri v2 kart denetimi (`scripts/board_chain_v2_check.sh`) | [`zincir_v2/`](zincir_v2/) | ADR-0027 | **GEÇMEDİ** (3 koşul) |
| Yük altında gerçek zamanlılık (`scripts/board_rt_load_check.sh`) | [`rt_yuk/`](rt_yuk/) | ADR-0031 | **EKSİK** (1 hücre geçersiz; kalan kural yok) |
| Canlı sensör arızası enjeksiyonu | — | ADR-0029 | **Atlandı** (süre) |
| Sensörler arası tutarlılık | — | ADR-0030 | **Atlandı** (süre) |

`bekleyen/`: `scripts/board_pending.sh` çıktısı (`OZET.md`, konsol kayıtları, `tiny-aero-pending.log`) ve kurulum
kayıtları. Aynı içerikli `.tar.gz` arşivleri eklenmedi.

## Resmî jüri koşusu (`resmi_calistir/`)

- `durum.json`: **basarili**, `commit_disi_degisiklik: false`, commit `b42e3d1`.
- macro F1 **0,949904**, `tidl_aktif` 1, 480 örnek; gecikme ort. 1,4959 ms, p95 1,5781 ms; 529,96 FPS;
  TIDL ↔ CPU argmax uyumu 0,983333; tepe bellek 60,8 MB.
- `karsilastirma.txt` (`scripts/sonuc_karsilastir.py`, ADR-0032): **KARAR: AYNI (çıkış 0)**. Commit'li O1
  referansına (2026-12-14) göre 480/480 aynı tahmin, en büyük |Δgüven| 0, ΔF1 0; model ve 4 TIDL dosyasının SHA'ları
  eşleşiyor. Bu, dördüncü bağımsız O1 koşusunun aynı sonucu verdiğidir; yeni bir doğruluk iddiası değildir.

## ADR-0027 sensör zinciri v2 (`zincir_v2/`): GEÇMEDİ

Ön koşu ızgarasında (6 ayar × 40 s) 2 ayar temizdi; seçim kuralı SPI 1 MHz, boşaltma 12 çerçeveyi seçti (CPU %24,5).
Aday `ardupilot-1125` v2 bu ayarla 600 s dinlenme koştu. Kural `docs/adr/0027-sensor-chain-v2.md` (ADR-0023 kural 2,
eşikler değişmeden); `karar.json` → `pass: false`. Kalan üç koşul, gerçek kart verisiyle:

| Koşul | Ölçülen | Sınır | Sonuç |
|---|---|---|---|
| `fifo_resets` 0 ve `read_errors` 0 (aday) | 6 FIFO sıfırlaması (hepsi `misaligned`), 0 okuma hatası, 146 düşen örnek | 0 / 0 | kaldı |
| Süreç CPU'su ≤ `dlpf` + 10 puan | aday %46,65 ↔ `dlpf` %30,83 (+15,82 puan) | +10 puan | kaldı |
| Öz-test `rehearsal_summary.py` çıkış 0 | çıkış 3 (`read_errors=1`) | 0 | kaldı |

Geçen koşullar: koşu ≥ 600 s, geçersiz pencere 0, hız 376,44 Hz (375 ± %1), boşta oranı 1,0, `ANOMALY` olayı 0,
aday v2 ve seçilen ayarlar `sensor_stats`'ta görünüyor.

Bilgi (karara girmez; konsol ve `jsonl` kayıtlarından):

- Adayın 6 sıfırlaması ilk pencereden 19,95 / 36,45 / 203,25 / 261,89 / 297,33 / 397,02 s sonra; o anki FIFO sayısı
  286–298 bayt (12'nin katı değil), önceki boşaltmadan beri 10,55–10,62 ms (nominal boşaltma aralığı; ana makine geç
  kalmadı). Bayt akışı çerçeve hizasını kaybetmiş. Aynı mekanizma `dlpf` referansında da görüldü: 4 `misaligned`
  sıfırlama, 64 düşen örnek (2026-12-15'te `dlpf`'de 2 sıfırlama vardı, nedeni kaydedilmedi; FIFO olay günlüğü v2 ile
  geldi). Yani bu, v2'ye özgü değil, büyük olasılıkla kart/sürücü düzeyinde bir FIFO hizalama sorunudur; ama ön kayıtlı kural adayda 0 ister.
- CPU farkının çoğu çekirdek (sistem) süresidir: kullanıcı +2,54 puan, sistem +13,29 puan (1125 Hz'de, 1 MHz SPI ile
  spidev okuması). v1 kart denetiminde (2026-12-15) fark +36,64 puandı (%68,19 ↔ %31,55); v2 bunu +15,82'ye indirdi,
  sınırın altına indiremedi.
- Öz-test (D) ve `dlpf` referansındaki (B) tek okuma hatası birer **açılış olayıdır**: ilk örnekten ≈ 0,34 s önce
  "implausible FIFO count 672" / "564" (> 512 bayt; ikisi de 12'nin tam katı), 0 düşen örnek. Sürücü
  (`_drain_fifo`) 512 bayt üstü sayıyı açılış boşaltması dalından önce okuma hatası sayıyor; bu bir sınıflandırma
  kusurudur ve B / D'nin çıkış 3'ünün nedenidir. Karar değişmez: aday dinlenme koşusunda okuma hatası 0'dı ve
  sıfırlama ile CPU koşulları bağımsız olarak kalıyor. Öz-testin diğer ölçütleri geçti: iki 8 Hz bölümü 0,295 ve
  0,276 s'de algılandı, dinlenmede yanlış bölüm 0.
- 1 MHz / 12 ön koşusu 40 s'de temizdi; dinlenmedeki ≈ 1 / 100 s sıfırlama hızında 40 s'de hiç olay görmeme
  olasılığı ≈ 0,67'dir, yani ön koşu bu hızı ayırt edemezdi.

Sonuç: varsayılan zincir **`dlpf` kalır**, v2 isteğe bağlı durur (`TINY_AERO_CHAIN_IMPL=v2`). ADR-0027 tek deneme
kuralı gereği daha iyi bir sonuç seçmek için yeniden koşulmaz.

## ADR-0031 yük altında gerçek zamanlılık (`rt_yuk/`): EKSİK

Matris {boşta, yük} × {tidl, cpu} × {varsayılan, sabit + SCHED_FIFO 50}, hücre başına 120 s, FIFO kipi; 4 çekirdek,
çıkarım çekirdeği 3, yük çekirdekleri 0–2. `rt_load_score.py` kararı: **EKSİK** (geçerli karar), kalan kural yok,
geçersiz hücre `yuk_cpu_varsayilan`.

| Arka uç | R1 sensör | R2 geçerlilik | R3 son tarih | R4 RT kötü değil |
|---|---|---|---|---|
| tidl | geçti | geçti | geçti (p99 11,62 ms ≤ 42,67) | geçti (11,62 ≤ 31,46 ms) |
| cpu | geçti | geçti | geçti (p99 11,20 ms ≤ 42,67) | değerlendirilemedi (D hücresi geçersiz) |

Yük altında pencere işleme gecikmesi (hazır pencere → karar günlükte) ve uçtan uca gecikme (en yeni örnek → karar):

| Hücre | win p50 / p99 / max ms | e2e p99 / max ms | kaçırılan son tarih |
|---|---|---|---|
| `yuk_tidl_varsayilan` | 10,07 / 28,60 / 65,65 | 49,43 / 115,74 | 0 |
| `yuk_tidl_rt` | 9,87 / **11,62** / 13,11 | **33,58** / 35,31 | 0 |
| `yuk_cpu_rt` | 9,54 / 11,20 / 12,58 | 33,31 / 53,58 | 0 |
| `yuk_cpu_varsayilan` (geçersiz) | 9,44 / 29,17 / 49,35 | −679,88 / 0,00 (geçersiz ölçü, aşağıya bakın) | 0 |

Boşta hücrelerinde win p99 12,01–13,08 ms, e2e p99 33,39–35,07 ms.

`yuk_cpu_varsayilan` neden geçersiz (G6): yük üreteci 65,007 s'de durduruldu (< 120 s). Kayıtlardan çıkan neden
(bilgi): bu hücrede IMU ilk saniyeden itibaren nominalin ≈ 2 katı çerçeve verdi (45104 örnek / 59,95 s = 752,4 Hz;
diğer hücreler ≈ 376,5 Hz; `timestamp_reanchors` 2790, diğerlerinde 0). Sürücünün FIFO zaman çizelgesi boşaltma
başına en çok yarım örnek aralığı geri çekilebildiği için örnek zaman damgaları ana makine saatinin koşu sonunda ≈ 56 s
ilerisine kaydı (son kaynak kaydında 52 s); `e2e = şimdi − t_mono` her pencerede negatif oldu. `--seconds 120` pencere sayısına (1406) çevrildiği için
koşu 59,95 s'de bitti, yük de erken durdu. 2× hızın donanım/ayar nedeni belirlenemedi (FIFO olay günlüğü kapalıydı);
hemen önceki ve sonraki hücreler normaldi. Hücredeki 1 FIFO sıfırlaması ve 1 okuma hatası (koşunun ≈ 21,7 s'sinde)
ikincildir.

Raporlama kusuru ve düzeltmesi: `e2e_max_ms` 0,0'dan başladığı için tüm değerler negatifken "max 0,00" yazıldı; bu
bir ölçüm değildi. Bu oturumdan sonra `src/tiny_aero/runtime.py` düzeltildi (`e2e_max` −∞'dan başlar, negatif e2e
sayısı `e2e_negative` olarak yazılır; sağlıklı koşunun özeti değişmez; regresyon testi `tests/test_rt_load.py`).
Bu oturumun kararı ve dosyaları değiştirilmedi. Aynı ham veriyle yeniden puanlama yapılmadı: e2e değerleri pencere
başına kaydedilmediği için yeniden hesaplanamaz, ve düzeltme hiçbir G/R kuralını etkilemez (karar yine EKSİK olurdu).

Bilgi: `bosta_tidl_rt` ve `bosta_cpu_rt` hücrelerinde birer FIFO sıfırlaması (16 / 17 düşen örnek) var; ikisi de
açılışta değil koşu ortasında (+38,8 s ve +80,6 s), okuma hatası yok, geçersiz pencere yok. Kayıp miktarı taşma
(≥ 42 çerçeve) değil, `misaligned` yeniden eşitlemesiyle uyumlu (neden günlüğe yazılmadı, çıkarımdır). R1 yalnızca
yük + RT hücrelerine uygulanır; iki `yuk_*_rt` hücresinde sıfırlama 0.

Sonuç: TIDL arka ucunda R1–R4 sağlandı (yük altında RT: win p99 11,62 ms ↔ varsayılan 28,60 ms; e2e p99 33,58 ↔
49,43 ms), ama ön kayıtlı karar iki arka ucu ister; CPU'nun D hücresi geçersiz olduğu için **karar EKSİK**:
sonuç yoktur, `yuk_cpu_varsayilan` hücresi yeniden koşulmalıdır. Varsayılan canlı davranış ve jüri yolu değişmez.

## Sınırlar

- Her denetim tek kart, tek oturum, tek koşu; tekrar yok. ADR-0031'de p99 hücre başına ≈ 1400 pencereden hesaplanır.
- Kart masada hareketsizdi; sınıflandırıcı doğruluğu kartta ölçülmez (etiketli titreşim yok). Uyarım öz-testtir.
- FIFO hizalama sıfırlamaları (`misaligned`) her iki zincirde ve RT hücrelerinde görüldü; nedeni (SPI / kart / sürücü)
  belirlenmedi. FIFO olay günlüğü ADR-0031 koşusunda kapalıydı.
- Sürücüde iki kusur bulundu, düzeltilmedi (kart doğrulaması gerektirir): (1) çerçeve hızı ODR'nin çok üstündeyken
  hata verilmiyor, zaman çizelgesi ileri kayıyor; (2) 512 bayt üstü açılış sayısı okuma hatası sayılıyor. ADR-0031
  geçerlilik denetimlerinde (G1–G6) örnek hızı ve e2e işareti denetimi yok; eklenmesi gelecekteki koşular için yeni
  ön kayıt ister, bu oturuma uygulanmaz.
- ADR-0029 ve ADR-0030 kart adımları süre nedeniyle atlandı; ikisinin de yalnızca kart dışı sonuçları vardır.
