# ADR-0034: Donanım FIFO'su canlı yolun varsayılan IMU okuma kipi (ön kayıt)

- Durum: Kabul; **kart kabul protokolü bekliyor** (sonraki O1 oturumu). Ön kayıt (2026-12-18): bu belge, kodu
  değiştiren commit'ten ve protokolün kart koşusundan **önce**, tek başına commit edildi. "Karar" ve "Kart kabul
  protokolü" bölümleri sonuçlar görüldükten sonra değiştirilmez; sapma olursa "Sonuç" bölümündeki "Plandan
  sapmalar"da gerekçesiyle yazılır.
- İlgili: [ADR-0029](0029-live-sensor-fault-injection.md) (sensör arızası kapısı, K1–K4),
  [ADR-0031](0031-realtime-under-load.md) (yük altında gerçek zamanlılık, FIFO kipinde koşuldu),
  [ADR-0009](0009-device-baseline-learning.md) (öğren ve izle), [ADR-0023](0023-ardupilot-sensor-chain.md) /
  [ADR-0027](0027-sensor-chain-v2.md) (yazılım zincirleri zaten yalnızca FIFO), sürücü
  `src/tiny_aero/sensors/icm20948_spi.py`, seçim `src/tiny_aero/cli.py` (`imu_read_mode`), servis
  `src/tiny_aero/service.py` (`imu_read_mode` anahtarı).
- Sonuç dosyaları (kart, sonra): `benchmarks/o1_<tarih>/fifo_varsayilan/`.

## Bağlam

ICM-20948 iki kipte okunabilir: `poll` (sürücü 375 Hz'de zamanlayıcıyla veri yazmaçlarını yoklar) ve `fifo`
(yonganın donanım FIFO'su, çerçeveler toplu boşaltılır). Bugüne kadar varsayılan `poll`'du; `fifo` isteğe bağlıydı
(`--imu-read-mode fifo` / `TINY_AERO_IMU_READ_MODE=fifo`). Kartta görülenler (hepsi gerçek O1, kart masada
hareketsiz):

| Koşu | Kip | Süre | Geçersiz pencere | Sürücü sayaçları | Kanıt |
|---|---|---|---|---|---|
| 2026-12-11 dayanıklılık | poll | 907 s | 255 / 10.546 (%2,4), hepsi `timestamp_gap` | — | `benchmarks/o1_2026-12-14/dayaniklilik_fifo/karsilastirma.json` (`poll_2026_12_11`) |
| 2026-12-14 dayanıklılık | fifo | 239 s | 0 / 2.812 | FIFO sıfırlama 0 | aynı dosya (`fifo`) |
| 2026-12-14 demo çekimi (öz-test uyarımı) | fifo | — | 0 / 609 | — | `benchmarks/o1_2026-12-14/OZET.md` |
| 2026-12-15 `dlpf` dinlenme | fifo | 598 s | 0 / 7.031 | FIFO sıfırlama 2, kayıp 33 | `benchmarks/o1_2026-12-15/sensor_chain/rest_dlpf_ozet.json` |
| 2026-12-16 `dlpf` referansı (ADR-0027) | fifo | 599 s | 0 / 7.031 | FIFO sıfırlama 5 (4 `misaligned` + 1 açılış okuma hatası), kayıp 64 | `benchmarks/o1_2026-12-16/zincir_v2/karar.json` |
| 2026-12-16 ADR-0031, 8 × 120 s | fifo | 960 s | 0 / 11.248 | FIFO sıfırlama 3 (2 boşta RT, 1 geçersiz hücrede) | `benchmarks/o1_2026-12-16/rt_yuk/OZET.md` |
| 2026-12-17 ADR-0031, 8 × 120 s | fifo | 960 s | 0 / 11.248 | FIFO sıfırlama 0, okuma hatası 0, kayıp 0 | `benchmarks/o1_2026-12-17/rt_yuk/OZET.md` |
| 2026-12-17 ADR-0029 sensör arızası kapısı | poll (varsayılan) | ~425 s | önce 141 / sonra 27 (dinlenme fazları) | kayıp 4.751, geç 4.518, yinelenen 10.859, FIFO sıfırlama 0 | `benchmarks/o1_2026-12-17/sensor_ariza/karar.json`, `OZET.md` |
| 2026-12-17 öğren-izle dinlenme | poll (varsayılan) | 2.754 s (45,9 dk) | 1.269 / 31.640 (%4,0); 318 `SENSOR_INVALID` olayı | kayıp 20.246, geç 20.019, yinelenen 66.431, FIFO sıfırlama 0 | `benchmarks/o1_2026-12-17/yanlis_alarm/izle.jsonl.gz` (`summary`), `benchmarks/o1_2026-12-17/OZET.md` |

2026-12-17'de ADR-0029 kapısı **K3 (dinlenmede sıfır sensör alarmı) yüzünden KALDI**; K1, K2, K4 geçti. Geçersiz
pencerelerin nedeni `timestamp_gap`'tir ve sürücünün kayıp/geç sayaçlarıyla uyumludur: kart betiği varsayılan
`poll` kipini kullandı (`benchmarks/o1_2026-12-17/OZET.md`). Aynı oturumda FIFO kipindeki 8 ADR-0031 hücresinde
geçersiz pencere de FIFO sıfırlaması da yoktu. Yani yoklama kipindeki örnek kaçırma, uzun canlı koşularda
kullanıcıya görünen bir sorundur (45,9 dk'da 318 `SENSOR_INVALID` olayı) ve ADR-0029 kapısını kaldırmaya yeter.

Bilinen FIFO riskleri (bu ADR bunları gizlemez):

1. **Koşu ortası FIFO sıfırlamaları.** 375 Hz `dlpf` zincirinde yukarıdaki FIFO koşularında koşu ortası
   sıfırlamaları: 2026-12-14 0 / 239 s, 2026-12-15 2 / 598 s, 2026-12-16 4 `misaligned` / 599 s (açılış okuma
   hatası hariç) ve 3 / 960 s, 2026-12-17 0 / 960 s; toplam 9 sıfırlama / ≈ 3.356 s ≈ **100 s'de 0,27**
   (oturumlar arası 0 ile 0,67 arası). 1.125 Hz zincirinde (ADR-0027 adayı) 6 / 600 s (100 s'de 1,0). Neden (SPI,
   kart, sürücü) belirlenmedi (`docs/LIMITATIONS.md`). Bu koşuların hiçbirinde sıfırlama geçersiz pencere
   üretmedi; ama her sıfırlama örnek kaybettirir ve akış pencereleyicisinin tamponunu sıfırlar (`window_reset`).
2. **Hız arızası işleme yeni.** 2026-12-17'de birleştirilen çerçeve hızı denetimi (`rate_faults`, arızada FIFO
   sıfırlaması, sürekli arızada `SensorError`) kartta yalnızca 2026-12-17 ADR-0031 koşusunda (8 × 120 s, 0 arıza)
   çalıştı; uzun koşuda kartta denenmedi.
3. **ADR-0029 K3 ile etkileşim.** ADR-0029 K3, dinlenme fazlarındaki (önce ve sonra, toplam 240 s) her
   `window_reset` kaydını sensör alarmı sayar. Yukarıdaki birleşik oranla 240 s'de beklenen sıfırlama sayısı
   ≈ 0,64'tür; sıfırlamalar bağımsız (Poisson) varsayılırsa en az bir sıfırlama olasılığı kabaca **%47**'dir.
   Bu, aşağıdaki A bölümünün FIFO ile de KALDI olabileceği anlamına gelir. Kural yine de değiştirilmez.

## Karar

1. `live`, `learn`, `record` ve `serve` için varsayılan IMU okuma kipi **`fifo`** olur. Öncelik sırası aynıdır:
   `--imu-read-mode` bayrağı, yoksa `TINY_AERO_IMU_READ_MODE`, yoksa `fifo`. `serve` yapılandırmasında
   `imu_read_mode` anahtarının varsayılanı `fifo` olur (servis ortam değişkenine bakmaz; değişmedi).
2. `poll` kaldırılmaz: `--imu-read-mode poll`, `TINY_AERO_IMU_READ_MODE=poll` ya da servis yapılandırmasında
   `"imu_read_mode": "poll"` ile seçilir.
3. Öz-test uyarımı (`live --stimulus selftest*`) artık varsayılan olarak FIFO kipinde çalışır (kartta 2026-12-14
   demo çekiminde FIFO + öz-test 0 / 609 geçersiz pencere; tek oturum). Yazılım zincirleri (`ardupilot-*`) zaten
   yalnızca FIFO'dur; değişmez.
4. `live` ve `serve` günlüğünün `identity` kaydına okuma kipi (`imu_read_mode`) ve sensör zinciri (`sensor_chain`)
   yazılır; koşunun hangi kipte yapıldığı günlükten okunabilir. Başka günlük alanı değişmez.
5. Demo ve kart betikleri (`demo_remote.sh`, `remote_session.sh`, `board_sensor_fault_check.sh`,
   `board_consistency_check.sh`) okuma kipini kendileri seçmedikçe CLI varsayılanını kullanır, yani FIFO'yu.
   `board_sensor_fault_check.sh` kullandığı okuma kipini çıktısına (`ortam.txt`, `OZET.md`) yazar ve isteğe bağlı
   `--imu-read-mode poll|fifo` kabul eder.
6. **Jüri yolu değişmez.** `olcum/calistir.py` → `degerlendir.sh` → `tiny_aero evaluate` sensör okumaz; `model/`,
   `test-seti/`, `degerlendir.sh`, `olcum/` ve `evaluate` değişmez. Test kümesi kullanılmaz.

Gerekçe: kartta bugüne kadarki tüm FIFO dinlenme koşularında (toplam ≈ 3.356 s + demo) geçersiz pencere 0'dır;
yoklama kipinde ise iki uzun koşuda %2,4 ve %4,0 geçersiz pencere vardır. Bilinen FIFO riskleri (sıfırlamalar,
yeni hız arızası işleme) aşağıdaki protokolle kartta ölçülür. Bu varsayılan, protokol koşulana kadar **yalnızca
yukarıdaki tabloda listelenen koşularla** kartta doğrulanmış sayılır.

## Kart kabul protokolü (ön kayıt; değiştirilmez)

Tek komut, kart masada hareketsiz: `sudo bash scripts/board_fifo_default_check.sh` (kuru çalıştırma:
`bash scripts/board_fifo_default_check.sh --dry-run`; kart sonucu değildir). Çıktı:
`benchmarks/o1_<tarih>/fifo_varsayilan/`. Betik okuma kipiyle ilgili hiçbir ortam değişkenini geçirmez
(`TINY_AERO_IMU_READ_MODE`, `TINY_AERO_SENSOR_CHAIN`, `TINY_AERO_CHAIN_IMPL`, `TINY_AERO_FIFO_DRAIN_SAMPLES`,
`TINY_AERO_SWITCH_INTERVAL_MS`, `TINY_AERO_ALARM_MODE`, `TINY_AERO_DEVICE_ALARM` silinir) ve `--imu-read-mode`
bayrağı vermez: **varsayılan yol** ölçülür. Arka uç `tidl` (`TINY_AERO_BACKEND` ile değiştirilebilir; değiştirilirse
`ortam.txt`'ye yazılır). Tahmini süre: A ≈ 8 dk, B ≈ 33 dk (öğrenme ≈ 2 dk + izleme 30 dk + model açılışları),
toplam ≈ 42 dk; `remote_session.sh --setup` (≈ 5 dk) ve 5 dk sıfırlama payıyla ≈ 52 dk. 1 saatlik randevuya dar
payla, 2 saatlik randevuya rahat sığar.

### A. ADR-0029 sensör arızası kapısı, FIFO ile yeni koşu

- `scripts/board_sensor_fault_check.sh` aynen (zaman çizelgesi, enjeksiyonlar, puanlayıcı
  `scripts/sensor_fault_gate.py score` değişmeden), okuma kipi varsayılan (FIFO). Çıktı
  `fifo_varsayilan/sensor_ariza/`.
- **ADR-0029 kuralları K1–K4 değiştirilmeden uygulanır** (eşikler, fazlar, `window_reset`'in K3'te alarm
  sayılması dahil). Bu **yeni bir koşudur**: 2026-12-17 KALDI kararı kayıtlı kalır ve değiştirilmez; bu koşu onu
  geçersiz kılmaz ya da "düzeltmez".
- A'nın sonucu: ADR-0029 puanlayıcısının `karar` alanı (GEÇTİ / KALDI). Geçerlilik (sağlanmazsa A **EKSİK**):
  `karar.json` okunabilir; `ariza.jsonl.gz` içindeki `identity` kaydında `imu_read_mode == "fifo"` ve
  `sensor_chain == "dlpf"`; kaynak `+inject` içerir ve `dryrun-sim:` ile başlamaz.

### B. Dinlenmede öğren ve izle, FIFO ile

1. `python3 -m tiny_aero learn --backend tidl --seconds 60 --ignore-idle-gate --out <taban>` (2026-12-17'deki
   gibi; kart hareketsiz olduğu için boşta kapısı atlanır). Taban oluşmazsa B **EKSİK**.
2. `python3 -m tiny_aero live --backend tidl --baseline <taban> --seconds 1800 --quiet --log izle.jsonl`
   (30 dk, uyarım yok).
3. Puanlama `scripts/fifo_default_score.py` (yalnızca standart kütüphane), şu sırayla:
   - **Geçerlilik (sağlanmazsa B EKSİK):** günlük okunur; `identity` kaydı var, kaynak gerçek sensör (`dryrun-sim:`
     öneki, `+inject`, `+selftest` yok), `identity.imu_read_mode == "fifo"`, `identity.sensor_chain == "dlpf"`;
     `summary` kaydı var; `health` kayıtlarında `device_baseline` dolu (taban kullanıldı).
   - **D1 (koşu sensör hatasıyla durmadı):** `summary.error` null. Değilse B **KALDI** (gözlenmiş bir arıza:
     ör. sürekli hız arızasında `SensorError`).
   - Süre geçerliliği: `summary.elapsed_s ≥ 0,98 × 1800 = 1764 s`. Değilse (ve D1 geçtiyse) B **EKSİK** (koşu dışarıdan
     kesildi).
   - **D2 (geçersiz pencere):** `summary.invalid_windows / summary.windows ≤ 0,005` (%0,5).
   - **D3 (yanlış anomali alarmı yok):** `event` kayıtlarında `SUSPECTED_ANOMALY` ya da `ANOMALY` durumuna geçiş
     sayısı + `device` kayıtlarında `DEVICE_ANOMALY` sayısı **= 0**.
   - B: D1, D2, D3 geçerse **GEÇTİ**, biri kalırsa **KALDI**.
   - **Rapor (karara girmez):** `sensor_stats` (`fifo_resets`, `rate_faults`, `read_errors`, `dropped`, `late`,
     `duplicates`, `timestamp_reanchors`), `summary.window_resets`, `SENSOR_INVALID` olay sayısı, geçersizlik
     nedenleri, `NOVEL_PATTERN` sayısı, etkin örnekleme hızı (`samples / elapsed_s`), çıkarım ve uçtan uca p99.
     FIFO sıfırlamaları **her zaman raporlanır**, 100 s başına oranla birlikte.

### Birleşik karar

- **KALDI**: A ya da B KALDI.
- **EKSİK**: hiçbiri KALDI değil, ama A ya da B EKSİK.
- **GEÇTİ**: A ve B ikisi de GEÇTİ.
- `kart_olcumu`: iki koşunun da kaynağı gerçek sensör ve `identity.board_model` dolu. Kuru çalıştırma
  (`--dry-run`, `dryrun-sim:`) ne çıkarsa çıksın kart sonucu değildir; puanlayıcı onu yalnızca `--allow-sim` ile
  puanlar ve "SİMÜLASYON" diye etiketler.
- Çıkış kodu: 0 GEÇTİ, 1 KALDI, 3 EKSİK, 2 okunamayan klasör / hatalı argüman (`rt_load_score.py` ile aynı).

### Sonuca göre ne olur (önceden yazıldı)

- **GEÇTİ:** varsayılan FIFO kalır. Belgeler "FIFO varsayılanı ADR-0034 protokolüyle kartta kabul edildi" der;
  ADR-0029'un yeni koşusu ADR-0029 "Sonuç"una yeni bir satır olarak eklenir (2026-12-17 satırı aynen kalır).
- **KALDI:** varsayılan, ayrı ve gerekçeli bir commit'le **`poll`'a geri alınır** (CLI, servis varsayılanı, betik
  açıklamaları, testler). Bu ADR'nin Durum satırı "KALDI, varsayılan geri alındı" olur; `poll`'un bilinen sorunu
  (yukarıdaki tablo) ve FIFO'nun neden kaldığı `docs/LIMITATIONS.md`'ye yazılır. `fifo` isteğe bağlı kip olarak
  kalır. Bu sonuç, yoklama kipinin daha iyi olduğu anlamına gelmez; yalnızca ön kayıtlı kabul koşulunun
  sağlanmadığı anlamına gelir.
- **EKSİK:** varsayılan FIFO kalır; belgeler "kart kabul protokolü tamamlanmadı" der. Protokol bir sonraki kart
  oturumunda **bir kez** aynen yinelenir; yeni eşik ya da kural eklenmez. Yarışma teslim tarihine (2026-12-20)
  kadar oturum yoksa durum "EKSİK" olarak kalır ve öyle yazılır.

Eşikler ve süreler sonuçlar görüldükten sonra değişmez. Kod hatası bulunursa düzeltilir, koşu yinelenir ve iki sonuç
da yazılır.

## Sonuç

Henüz yok. Kart koşusu bekliyor (`sudo bash scripts/board_fifo_default_check.sh`).

## Plandan sapmalar

Henüz yok.
