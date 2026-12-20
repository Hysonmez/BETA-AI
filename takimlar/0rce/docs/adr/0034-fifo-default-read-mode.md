# ADR-0034: Donanım FIFO'su canlı yolun varsayılan IMU okuma kipi (ön kayıt)

- Durum: **KALDI, varsayılan geri alındı** (kart kabul protokolü 2026-12-18, gerçek O1: A KALDI, B GEÇTİ; varsayılan
  okuma kipi ön kayıt gereği yeniden `poll`, `fifo` isteğe bağlı; ayrıntı "Sonuç"). Ön kayıt (2026-12-18): bu belge, kodu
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
| 2026-12-16 ADR-0031, 8 × 120 s | fifo | 960 s | 0 / 11.248 | FIFO sıfırlama 3 (2 boşta RT, 1 geçersiz `yuk_cpu_varsayilan` hücresinde; o hücrede 1 okuma hatası da var, düzeltme 2026-12-18) | `benchmarks/o1_2026-12-16/rt_yuk/OZET.md` |
| 2026-12-17 ADR-0031, 8 × 120 s | fifo | 960 s | 0 / 11.248 | FIFO sıfırlama 0, okuma hatası 0, kayıp 0 | `benchmarks/o1_2026-12-17/rt_yuk/OZET.md` |
| 2026-12-17 ADR-0029 sensör arızası kapısı | poll (varsayılan) | ~425 s | önce 141 / sonra 27 (dinlenme fazları) | kayıp 4.751, geç 4.518, yinelenen 10.859, FIFO sıfırlama 0 | `benchmarks/o1_2026-12-17/sensor_ariza/karar.json`, `OZET.md` |
| 2026-12-17 öğren-izle dinlenme | poll (varsayılan) | 2.754 s (45,9 dk) | 1.269 / 31.640 (%4,0); 318 `SENSOR_INVALID` olayı | kayıp 20.246, geç 20.019, yinelenen 66.431, FIFO sıfırlama 0 | `benchmarks/o1_2026-12-17/yanlis_alarm/izle.jsonl.gz` (`summary`), `benchmarks/o1_2026-12-17/OZET.md` |

2026-12-17'de ADR-0029 kapısı **K3 (dinlenmede sıfır sensör alarmı) yüzünden KALDI**; K1, K2, K4 geçti. Geçersiz
pencerelerin nedeni `timestamp_gap`'tir ve sürücünün kayıp/geç sayaçlarıyla uyumludur: kart betiği varsayılan
`poll` kipini kullandı (`benchmarks/o1_2026-12-17/OZET.md`). Aynı oturumda FIFO kipindeki 8 ADR-0031 hücresinde
geçersiz pencere de FIFO sıfırlaması da yoktu. Yani yoklama kipindeki örnek kaçırma, uzun canlı koşularda
kullanıcıya görünen bir sorundur (45,9 dk'da 318 `SENSOR_INVALID` olayı) ve ADR-0029 kapısını kaldırmaya yeter.

Bilinen FIFO riskleri (bu ADR bunları gizlemez):

1. **Koşu ortası FIFO sıfırlamaları.** 375 Hz `dlpf` zincirinde yukarıdaki FIFO koşularında (dinlenme ve
   ADR-0031 yük hücreleri; kart hareketsiz) sıfırlamalar: 2026-12-14 0 / 239 s, 2026-12-15 2 / 598 s, 2026-12-16
   5 / 599 s (4 `misaligned` + 1 açılış okuma hatası) ve 3 / 960 s (biri okuma hatası olan hücrede), 2026-12-17
   0 / 960 s; toplam ≈ 3.356 s. Okuma hatasıyla gelen sıfırlamalar **ikisinde de hariç** tutulursa 8 sıfırlama
   (100 s'de ≈ 0,24), **ikisinde de dahil** edilirse 10 sıfırlama (100 s'de ≈ 0,30) (düzeltme 2026-12-18: ilk
   yazımda yalnızca biri hariç tutulmuş, 9 / 100 s'de 0,27 verilmişti; koşu başına 0 ile 0,67 (hariç) ya da
   0,83 (dahil) arası). 1.125 Hz zincirinde (ADR-0027 adayı) 6 / 600 s (100 s'de 1,0). Neden (SPI,
   kart, sürücü) belirlenmedi (`docs/LIMITATIONS.md`). Bu koşuların hiçbirinde sıfırlama geçersiz pencere
   üretmedi; ama her sıfırlama örnek kaybettirir ve akış pencereleyicisinin tamponunu sıfırlar (`window_reset`).
2. **Hız arızası işleme yeni.** 2026-12-17'de birleştirilen çerçeve hızı denetimi (`rate_faults`, arızada FIFO
   sıfırlaması, sürekli arızada `SensorError`) kartta yalnızca 2026-12-17 ADR-0031 koşusunda (8 × 120 s, 0 arıza)
   çalıştı; uzun koşuda kartta denenmedi.
3. **ADR-0029 K3 ile etkileşim.** ADR-0029 K3, dinlenme fazlarındaki (önce ve sonra, toplam 240 s) her
   `window_reset` kaydını sensör alarmı sayar. Yukarıdaki birleşik oranlarla 240 s'de beklenen sıfırlama sayısı
   ≈ 0,57–0,72'dir; sıfırlamalar bağımsız (Poisson) varsayılırsa en az bir sıfırlama olasılığı kabaca
   **%44–%51**'dir (düzeltme 2026-12-18; ilk yazımda %47).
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

Gerekçe: kartta bugüne kadarki tüm FIFO koşularında (dinlenme, ADR-0031 yük hücreleri, öz-test çekimi; toplam
≈ 3.356 s + demo; ifade düzeltmesi 2026-12-18) geçersiz pencere 0'dır;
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

**2026-12-18, gerçek T3 Gemstone O1 (kart hareketsiz), repo `7898ee5`: KALDI** (A KALDI, B GEÇTİ). Komut
`sudo bash scripts/board_fifo_default_check.sh`, 39 dk; puanlayıcı `scripts/fifo_default_score.py` değiştirilmeden.
Ham sonuçlar: `benchmarks/o1_2026-12-18/fifo_varsayilan/` (`karar.json`, `OZET.md`); oturum özeti
`benchmarks/o1_2026-12-18/OZET.md`. Geçerlilik koşullarının hepsi sağlandı (her iki günlükte `identity.imu_read_mode`
`fifo`, `sensor_chain` `dlpf`, kaynak gerçek sensör, A'da `+inject`; `kart_olcumu` doğru).

| Bölüm | Karar | Ayrıntı |
|---|---|---|
| A. ADR-0029 kapısı, FIFO ile yeni koşu | **KALDI** | K1 (dört arızanın dördü), K2 (her birinden sonra 1 pencerede dönüş), K4 geçti; K3 "önce" geçti (1.408 pencere: geçersiz 0, `SENSOR_INVALID` 0, tampon sıfırlama 0); **K3 "sonra" kaldı** (1.405 pencere: geçersiz 0, `SENSOR_INVALID` 0, **tampon sıfırlama 1**) |
| B. Dinlenmede öğren-izle, 60 s + 1800 s | **GEÇTİ** | D1 (`summary.error` null), D2 (geçersiz pencere **0 / 21.093**, sınır %0,5), D3 (anomali geçişi 0, `DEVICE_ANOMALY` 0) geçti; süre 1.798,5 s |

**Hangi bölüm kaldı (Ek not 3 gereği açıkça):** yalnızca **A**, ve A içinde yalnızca **K3'ün `window_reset`
sayımı** yüzünden. ADR-0029 kapısının "sonra" dinlenme fazında (120 s) tek bir FIFO sıfırlaması pencereleyici
tamponunu sıfırladı (`window_reset`, fazın ≈ 10,6. saniyesi); K3 her `window_reset`'i sensör alarmı sayar. Aynı fazda
geçersiz pencere **0**, `SENSOR_INVALID` olayı **0**'dı; A koşusunun sürücü sayaçları FIFO sıfırlama 1, kayıp 16,
geç 1, okuma hatası 0, hız arızası 0. Bu, Bağlam risk 3'te önceden yazılan durumdur (240 s'de en az bir sıfırlama
olasılığı ≈ %44–%51). **B geçti.** Hata türü: hiçbir bölümde `summary.error` yoktu (A'nın kaldığı yer bir hata değil,
ön kayıtlı K3 sayımıdır).

B raporu (karara girmez): etkin hız 375,60 Hz; FIFO sıfırlama 4 (100 s'de 0,22), tampon sıfırlama 4; kayıp 64,
geç 1, okuma hatası 0, hız arızası 0, yinelenen 0, zaman damgası yeniden bağlama 0; `SENSOR_INVALID` 0;
`NOVEL_PATTERN` 0; çıkarım p99 1,96 ms (TIDL), uçtan uca p99 38,2 ms, en yüksek RSS 60,4 MB. Bu 30 dk'lık FIFO
koşusu, kartta şimdiye kadarki en güçlü dinlenme kanıtıdır (0 geçersiz pencere, 0 sensör alarmı, 0 anomali alarmı);
Bağlam risk 2'deki hız arızası işleme uzun koşuda ilk kez çalıştı ve hiç tetiklenmedi.

**Ön kayıtlı sonuç uygulandı ("Sonuca göre ne olur", KALDI):** varsayılan okuma kipi ayrı ve gerekçeli bir commit'le
`poll`'a geri alındı (CLI `DEFAULT_IMU_READ_MODE`, servis `imu_read_mode` varsayılanı, konsol satırları, betik
açıklamaları, testler). `fifo` isteğe bağlı kip olarak aynen kalır (`--imu-read-mode fifo`,
`TINY_AERO_IMU_READ_MODE=fifo`, servis yapılandırmasında `"imu_read_mode": "fifo"`); jüri yolu değişmedi. `poll`'un
bilinen sorunu ve FIFO'nun neden kaldığı `docs/LIMITATIONS.md` md. 7'dedir.

**Asimetri (Ek not 3):** geri dönülen `poll` kipi aynı protokolü kayıtlı kanıtla **daha geniş farkla geçemez**:
A'da 2026-12-17 ADR-0029 koşusu (poll) K3'te KALDI verdi (dinlenme fazlarında 141 ve 27 geçersiz pencere, 36 ve 7
`SENSOR_INVALID` olayı; `benchmarks/o1_2026-12-17/sensor_ariza/karar.json`); B'de 2026-12-17 poll öğren-izle
dinlenme koşusunda geçersiz pencere %4,0'dı (1.269 / 31.640; D2 sınırı %0,5;
`benchmarks/o1_2026-12-17/yanlis_alarm/izle.jsonl.gz`). Bu sonuç yoklama kipinin daha iyi olduğu anlamına gelmez;
yalnızca FIFO için ön kayıtlı kabul koşulunun sağlanmadığı anlamına gelir. Geri almanın kendisini değiştirmek bu
ADR'nin yeniden yazımıyla değil, ayrı ve gerekçeli yeni bir kararla yapılabilir; böyle bir karar alınmadı.

ADR-0029'a etkisi: bu koşu ADR-0029 "Sonuç"una 2026-12-18 satırı olarak eklendi (KALDI); 2026-12-17 satırı aynen
kalır.

Resmî jüri betiği aynı oturumda: `olcum/calistir.py` basarili, macro F1 0,949904; sonuç karşılaştırıcı (ADR-0032)
AYNI (`benchmarks/o1_2026-12-18/resmi_calistir/`).

## Plandan sapmalar

Yok. Protokol ön kayıttaki tek komutla, varsayılan yolla, eşik ve kurallar değiştirilmeden koşuldu ve puanlandı.
Kart koşusundan önce yazılan açıklamalar aşağıdaki "Ek notlar" bölümündedir; hiçbiri eşik, kural ya da sonuca göre
yapılacak işi değiştirmez.

## Ek notlar (2026-12-18, kart koşusundan önce; kurallar değişmedi)

Bu notlar ön kayıttan sonra, ama protokol kartta hiç koşulmadan, bir kod incelemesi üzerine eklendi. "Karar",
"Kart kabul protokolü" ve "Sonuca göre ne olur" bölümlerinin kural metni değiştirilmedi.

1. **Doğruluk düzeltmeleri (Bağlam).** 2026-12-16 ADR-0031 satırına geçersiz `yuk_cpu_varsayilan` hücresindeki
   1 okuma hatası eklendi (`benchmarks/o1_2026-12-16/rt_yuk/OZET.md`, "1 / 1 / 0 / 0"). Sıfırlama oranında
   okuma hatası sıfırlamalarına tek kural uygulanır; iki sayı birlikte verilir (8 → 100 s'de ≈ 0,24, %44; 10 →
   100 s'de ≈ 0,30, %51); ilk yazımdaki 9 / 0,27 / %47 iki koşuya farklı kural uyguluyordu. "FIFO dinlenme
   koşuları" ifadesi yük hücrelerini ve öz-test çekimini de kapsadığı için "FIFO koşuları (dinlenme, yük
   hücreleri, öz-test çekimi)" olarak düzeltildi.
2. **D1'in yorumu.** D1'in başlığı "koşu sensör hatasıyla durmadı" der, ama kural metni `summary.error` null'dır.
   Kural metni geçerlidir: **sensör dışı hatalar dahil her `summary.error`** (ör. TIDL/model hatası, disk dolu)
   B'yi KALDI yapar; başlık yalnızca beklenen nedeni anlatır. Bu, sonuçlar görülmeden önce yazılan yorumdur;
   kural daraltılmadı. Okurun nedeni görebilmesi için puanlayıcı hatanın türünü (`hata_turu`) ve bunun bir
   `SensorError` olup olmadığını (`sensor_hatasi`) `karar.json` ve `OZET.md`'ye yazar (karara girmez). Ters yönde:
   60 s öğrenme adımı bir `SensorError` ile durursa taban oluşmaz ve B ön kayıt gereği **EKSİK** kalır; puanlayıcı
   bu durumu `dinlenme/learn.txt`'ten okuyup "öğrenme adımı SensorError ile durdu" diye raporlar. Bir KALDI ya da
   EKSİK kaydedilirken hatanın türü Sonuç'ta açıkça yazılır.
3. **KALDI sonucundaki asimetri.** KALDI'da ön kayıtlı iş varsayılanı `poll`'a geri almaktır; bu not onu
   değiştirmez. Ama kayıtlı kanıtla `poll` aynı protokolü daha geniş farkla geçemez: A'da 2026-12-17 ADR-0029
   koşusu (poll) K3'te KALDI verdi (dinlenme fazlarında 141 ve 27 geçersiz pencere,
   `benchmarks/o1_2026-12-17/sensor_ariza/karar.json`), B'nin D2 sınırı %0,5 iken 2026-12-17 poll öğren-izle
   koşusunda geçersiz pencere %4,0'dı (`benchmarks/o1_2026-12-17/yanlis_alarm/izle.jsonl.gz`, `summary`). Bağlam
   risk 3'e göre tek bir FIFO sıfırlaması A'yı K3 üzerinden kaldırabilir (%44–%51). Bu yüzden bir KALDI
   kaydedilirken Sonuç bölümüne şunlar **açıkça** yazılır: hangi bölümün kaldığı (A mı, B mi; A ise K3'ün
   `window_reset` sayımından mı), ve geri dönülen `poll` kipinin aynı protokolü kayıtlı kanıtla geçmediği. Geri
   almanın kendisini değiştirmek bu ADR'nin yeniden yazımıyla değil, ayrı ve gerekçeli bir kararla yapılabilir.
4. **Puanlayıcı sağlamlığı (kod düzeltmesi, kural değil).** Puanlayıcının çökmesi artık her zaman çıkış kodu 2
   ("puanlanamadı") verir, asla 1 (KALDI) değil; kesik gzip ya da okunamayan günlük ilgili bölümü EKSİK yapar
   (nedeni yazılır); JSON nesnesi olmayan satırlar okunamaz satır sayılır; nesne olmayan `karar.json` A'yı EKSİK
   yapar. Kart betiği 0/1/3 kodunu ancak `karar.json` yazılmış ve aynı kararı taşıyorsa kabul eder, değilse 2
   sayar. "SİMÜLASYON" etiketi yalnızca kaynak `dryrun-sim:` ile başlıyorsa kullanılır; gerçek sensörlü bir kart
   koşusunda bir bölüm eksikse etiket "kart, eksik bölüm: …" olur.
