# ADR-0031: Yük altında uçtan uca gerçek zamanlılık: çekirdek sabitleme + SCHED_FIFO (ön kayıt)

- Durum: Ön kayıt; **kart koşusu 2026-12-16: EKSİK** (TIDL R1–R4 geçti, CPU D hücresi geçersiz; "Sonuç"); **yeniden koşu 2026-12-17: GEÇTİ** (8/8 hücre geçerli, iki arka uçta R1–R4 geçti; 2026-12-16 kararı değişmez). Bu belge; kod, betikler ve kuralı yargılayacak her koşu
  (kart, ARM64 kapsayıcısı, Mac) yapılmadan **önce** commit edildi. "Karar" bölümü sonuçlar görüldükten sonra
  değiştirilmez; sapma olursa "Sonuç" bölümündeki "Plandan sapmalar"da gerekçesiyle yazılır.
- İlgili: [ADR-0014](0014-service-mode.md) (canlı akış), [ADR-0025](0025-tidl-scaling.md) ve `scripts/tidl_perf.py`
  (yalıtılmış çıkarım gecikmesi, boşta ↔ yük), `src/tiny_aero/runtime.py` (`run_stream`, `RuntimeStats.summary`),
  `src/tiny_aero/cli.py` (`cmd_live`, `--imu-read-mode`), sürücü sayaçları `src/tiny_aero/sensors/base.py`
  (`SensorStats`).
- Sonuç dosyaları: yalnızca kart, `benchmarks/o1_<tarih>/rt_yuk/` (ham JSONL + `karar.json` + `OZET.md`).

## Bağlam

Bugüne kadar kartta ölçülenler:

- **Yalıtılmış çıkarım** (`scripts/tidl_perf.py`, `benchmarks/o1_2026-12-14/tidl_perf/`): `session.run` gecikmesi,
  boşta ve 3 meşgul döngü süreci (çekirdek − 1) altında. Bu, sensör okuma, pencereleme, doğrulama, olay makinesi ve
  günlük yazma olmadan **yalnızca modeli** ölçer.
- **Dinlenmede uçtan uca canlı akış**, rakip CPU yükü **olmadan**: poll kipinde 15 dk dayanıklılık koşusunda
  255 pencere (%2,4) `timestamp_gap` ile geçersiz (`benchmarks/o1_2026-12-11/README.md`); FIFO kipinde 240 s
  koşuda 0/2812 geçersiz pencere, 0 FIFO sıfırlaması, 0 okuma hatası
  (`benchmarks/o1_2026-12-14/dayaniklilik_fifo/ozet.json`).

Ölçülmemiş olan: **rakip CPU yükü altında uçtan uca** davranış (sensör okuma → pencere → çıkarım → karar).
Gerçek bir İHA bilgisayarında izleme süreci tek başına çalışmaz (uçuş yazılımı, telemetri, kayıt). Yük altında
okuyucu iş parçacığı geç uyanırsa donanım FIFO'su taşar (FIFO sıfırlaması, kayıp örnek), örnek zaman çizelgesinde
boşluk oluşur (`timestamp_gap` → geçersiz pencere) ya da tüketici geride kalır (kuyruk taşması, karar gecikmesi).
Linux'ta bunun bilinen karşılığı süreci bir çekirdeğe sabitlemek (`sched_setaffinity`) ve gerçek zamanlı
zamanlama sınıfına almaktır (`SCHED_FIFO`). Bu ADR, ikisini **isteğe bağlı** bayraklar olarak ekler ve yük altında
işe yarayıp yaramadığını önceden yazılmış bir kuralla, yalnızca kartta, ölçer.

## Hipotez

H1: FIFO okuma kipinde, çıkarım çekirdeği dışındaki tüm çekirdekler meşgulken, `--cpu-affinity <son çekirdek>
--rt-priority 50` ile çalışan canlı koşu hem TIDL hem CPU arka ucunda (a) sıfır sensör kaybı/hatası ve sıfır geçersiz
pencere verir, (b) pencere işleme gecikmesinin p99'u adım süresinin yarısının altında kalır ve (c) aynı yük altındaki
varsayılan (sabitlemesiz, `SCHED_OTHER`) koşudan kötü değildir.

## Genel kurallar

- **Jüri yolu değişmez.** `model/`, `test-seti/`, `degerlendir.sh`, `olcum/` (`calistir.py`), resmî değerlendirme
  (`evaluate`), varsayılan canlı davranış ve varsayılan günlük içeriği değişmez. Yeni davranış yalnızca yeni
  bayraklarla açılır; bayrak verilmezse `cmd_live` `run_stream`'i bugünkü argümanlarla çağırır ve özet kaydına yeni
  anahtar eklenmez.
- **Varsayılan, sonuç ne olursa olsun değişmez.** Sabitleme/RT'yi varsayılan yapmak ayrı bir ADR ister (root ya da
  `CAP_SYS_NICE` gerektirir, sistemin geri kalanını aç bırakma riski vardır).
- **Test kümesi kullanılmaz.** Bu çalışma etiketli veri okumaz.
- **Kart kuralları:** `/boot` ve imaj değişmez, paket kurulmaz, sistem ayarı (ör. `sched_rt_runtime_us`, CPU
  frekans yöneticisi) değişmez; yalnızca okunur ve `ortam.txt`'ye yazılır. Yük üreteci saf Python/stdlib'dir ve
  çıkışta (tuzak ile) durdurulur.
- **Dürüstlük:** sonuç yalnızca gerçek O1 kartından gelir. Mac ya da ARM64 kapsayıcısında yapılan kuru
  çalıştırmalar betiklerin çalıştığını gösterir; sayıları sonuç değildir ve belgelere sonuç olarak yazılmaz.

## Karar (protokol, değiştirilmez)

### Uygulama (isteğe bağlı bayraklar, `live`)

- `--cpu-affinity LİSTE` (ör. `3`, `2,3`, `0-2`): `os.sched_setaffinity(0, LİSTE)`, model açılmadan ve okuyucu
  iş parçacığı başlamadan **önce** (sonradan açılan iş parçacıkları devralır). Bu çağrı yalnızca çağıran iş
  parçacığını değiştirdiğinden aynı ayar o anda **zaten çalışan** diğer iş parçacıklarına da (`/proc/self/task`,
  ör. numpy içe aktarılırken başlayan OpenBLAS havuzu) tek tek uygulanır; sayıları günlüğe yazılır
  (`other_threads`, `other_threads_applied`, `other_thread_errors`). Varsayılan: kapalı.
- `--rt-priority N` (1..99): `os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(N))`, aynı anda ve aynı
  şekilde zaten çalışan iş parçacıklarına da. N > 50 ise uyarı yazılır (PREEMPT_RT çekirdekte iş parçacıklı kesme
  işleyicileri, SPI dâhil, `SCHED_FIFO 50`'dedir). Varsayılan: kapalı.
- İkisi de izin yoksa (root değil) ya da platform desteklemiyorsa (macOS'ta bu çağrılar yok) koşu **durmaz**:
  stderr'e açık bir satır yazılır ve günlükte uygulanmadığı (`applied: false`, neden) kaydedilir.
- `--latency-stats`: pencere işleme gecikmesi = pencere hazır olduğu an (pencereleyici pencereyi döndürdü) ile
  kararın günlüğe yazıldığı an (`window` ve olay kayıtları yazıldıktan sonra) arasındaki monotonik süre. Özet
  kaydına **yalnızca yeni** anahtarlar eklenir: `win_p50_ms`, `win_p99_ms`, `win_max_ms`, `win_mean_ms`, `hop_ms`
  (= adım / örnekleme hızı), `deadline_misses` (gecikme > `hop_ms` olan pencere sayısı), `e2e_p50_ms`,
  `e2e_max_ms`, `queue_depth_max`. `--cpu-affinity`, `--rt-priority` ya da `--resource-interval > 0` bunu da açar.
- `--resource-interval S` (varsayılan 0 = kapalı): her S saniyede bir `resource` kaydı (süreç CPU %, anlık RSS,
  sistem CPU % ve yük ortalaması; okunamayan alan null).
- Bayraklardan biri verildiyse `identity` kaydından hemen sonra bir `rt_settings` kaydı (istenen ve uygulanan
  ayarlar, okuma kipi, sensör zinciri, adım, `hop_ms`) yazılır; aynı blok özet kaydına `rt` anahtarıyla eklenir.
- `serve` (ADR-0014) yapılandırma dosyası kullanır, `live` argümanlarını paylaşmaz: bu ADR'de değişmez.

### Yük üreteci (`scripts/cpu_load.py`)

N süreç, her biri saf Python tamsayı döngüsü (paket yok); süreç i, verilen çekirdek listesinin `i mod |liste|`.
elemanına sabitlenir. Süre dolunca ya da SIGTERM/SIGINT ile temiz kapanır; PID'leri bir PID dosyasına yazar;
bitişte JSON özet (süreç sayısı, istenen/uygulanan sabitleme, geçen süre) basar. Üst süreç ölürse işçiler kendiliğinden
çıkar.

### Matris (sabit, `scripts/board_rt_load_check.sh`)

Kartın çekirdek sayısı `N` (`nproc`; O1'de 4). Çıkarım çekirdeği `C = N − 1`; yük çekirdekleri `0 .. N − 2`.

| Eksen | Değerler |
|---|---|
| yük | `bosta` (yük yok) · `yuk` (`N − 1` meşgul döngü süreci, çekirdek `0 .. N − 2`'ye birer birer sabitli) |
| arka uç | `tidl` · `cpu` (`--backend tidl` / `--backend cpu`, CPU'ya geçiş yok) |
| kip | `varsayilan` (sabitleme yok, `SCHED_OTHER`) · `rt` (`--cpu-affinity C --rt-priority 50`) |

Her hücre: `python3 -m tiny_aero live --backend <B> --imu-read-mode fifo --seconds 120 --quiet --latency-stats
--resource-interval 5 --log <hücre>.jsonl`, varsayılan sensör zinciri (`dlpf`), adım 32 (hop 85,33 ms), kart
hareketsiz, uyarım yok. Hücre başına 120 s; yük üreteci canlı koşudan önce başlar ve koşu bitince durdurulur.
Sıra sabittir: her arka uç için (`tidl`, sonra `cpu`) `bosta_varsayilan`, `bosta_rt`, `yuk_varsayilan`, `yuk_rt`.
Toplam: 8 × 120 s = 16 dk + model açılışları ≈ 18–20 dk. Dosya adı: `<yük>_<arka uç>_<kip>.jsonl`, yük
özeti `<hücre>_yuk.json`, konsol `<hücre>_konsol.txt`.

### Hücre geçerliliği (G)

Bir hücre ancak şunların hepsi sağlanırsa puanlanır, aksi hâlde "geçersiz" sayılır:

- G1: günlükte `identity` ve tek `summary` kaydı var, `summary.error` null; R1–R3'ün okuduğu ölçülerin hepsi sayı:
  `sensor_stats.fifo_resets`, `sensor_stats.read_errors`, `sensor_stats.dropped`, `summary.queue_overflow`,
  `summary.invalid_windows`, `win_p99_ms`, `deadline_misses`, `hop_ms`. Eksik ya da sayı olmayan ölçü bir ölçüm
  boşluğudur, gözlenmiş bir kalma değildir: hücre geçersizdir (EKSİK), kural kalmış sayılmaz (KALDI değil).
- G2: kaynak gerçek sensör (`dryrun-sim:` öneki, `+inject`, `+selftest` yok); `rt_settings.imu_read_mode == "fifo"`.
- G3: `summary.backend` hücrenin arka ucuna eşit (TIDL hücresi CPU'ya düşmüşse geçersiz).
- G4: `summary.windows ≥ ⌈0,9 × 120 × 375 / 32⌉` (= 1266).
- G5: `rt` hücrelerinde sabitleme `[C]` olarak ve `SCHED_FIFO` önceliği 50 olarak **uygulanmış**; ikisi de o anda
  çalışan tüm diğer iş parçacıklarına uygulanmış (`other_threads_applied == other_threads`); `varsayilan`
  hücrelerinde ikisi de istenmemiş.
- G6: `yuk` hücrelerinde yük özeti var, süreç sayısı `N − 1`, sabitleme uygulanmış ve `C`'yi içermiyor, geçen süre
  ≥ 120 s; `bosta` hücrelerinde yük özeti yok.

### Kural (ön kayıt; `scripts/rt_load_score.py` bu kuralı mekanik uygular)

Her arka uç B ∈ {tidl, cpu} için Y = `yuk_B_rt`, D = `yuk_B_varsayilan`:

- **R1 (sensör):** Y'de `sensor_stats.fifo_resets = 0`, `sensor_stats.read_errors = 0`, `sensor_stats.dropped = 0`
  ve `summary.queue_overflow = 0`.
- **R2 (geçerlilik):** Y'de `summary.invalid_windows = 0` (`timestamp_gap` dâhil her neden).
- **R3 (son tarih):** Y'de `win_p99_ms ≤ 0,5 × hop_ms` (= 42,67 ms) ve `deadline_misses = 0`.
- **R4 (RT kötü değil):** `win_p99_ms(Y) ≤ win_p99_ms(D) + max(1,0 ms; 0,10 × win_p99_ms(D))`.

Gerekli hücreler: `yuk_tidl_rt`, `yuk_tidl_varsayilan`, `yuk_cpu_rt`, `yuk_cpu_varsayilan`.

- **KALDI**: geçerli bir gerekli hücrede R1–R4'ten biri sağlanmazsa (R4 yalnızca Y ve D geçerliyse
  değerlendirilir). **Olumsuz sonuç budur**: bu yükte sabitleme + RT, son tarihi ve sensör bütünlüğünü korumuyor.
- **EKSİK**: hiçbir kural kalmadıysa ama gerekli bir hücre yok ya da geçersizse. Sonuç yoktur; yeniden koşu gerekir.
- **GEÇTİ**: dört gerekli hücre geçerli ve R1–R4 iki arka uçta da sağlanıyor.
- `kart_olcumu`: tüm puanlanan hücrelerde `identity.board_model` dolu ve kaynak gerçek sensör. Değilse karar
  ne olursa olsun "kart sonucu değil" diye etiketlenir (kuru çalıştırma SİMÜLASYON olarak).

**Bilgi (karara girmez):** `bosta_*` hücrelerinin aynı ölçüleri; `yuk_*_varsayilan` hücrelerinin R1–R3 durumu
(varsayılan da geçiyorsa yorum: "bu yükte sabitleme/RT gerekli değil"; yine de karar yukarıdaki kurala göredir);
`timestamp_gap` sayısı; `e2e_*` (en yeni örnek → karar), `infer_p99_ms`, `queue_depth_max`; `resource` kayıtları
(süreç ve sistem CPU %).

### Riskler ve bilinen sınırlar (ön kayıtta yazıldı)

- Yük çekirdek `C`'yi boş bırakır; varsayılan zamanlayıcı canlı süreci büyük olasılıkla zaten `C`'ye taşır. Bu
  nedenle R4, RT'nin **zarar vermediğini** sınar; RT'nin kazancı yük `C`'yi de kapsadığında daha büyük olabilir.
  Bu ağır senaryo (yük tüm çekirdeklerde) bu matriste **yok**; gerekirse ayrı ön kayıt.
- `rt` hücresinde süreçteki tüm iş parçacıkları aynı çekirdekte `SCHED_FIFO 50`'dedir: ana iş parçacığı, ayarlar
  uygulandığında zaten çalışanlar (ör. numpy içe aktarılırken başlayan OpenBLAS havuzu; G5 bunu sayılarla
  denetler) ve sonradan açılanlar (sensör okuyucu). ONNX Runtime `--threads 1` ile çalışır, ayrı bir iş parçacığı
  havuzu açmaz. Eşit öncelikte zaman dilimi yoktur. Bir iş parçacığı meşgul beklerse diğerleri aç kalabilir; bu, R1–R3'te
  görünür (ölçmek istediğimiz şey de budur). Çekirdeğin RT kısıtlaması (`sched_rt_runtime_us`) değiştirilmez,
  yalnızca kaydedilir.
- Çekirdek PREEMPT_RT ise iş parçacıklı kesme işleyicileri (SPI dâhil) de `SCHED_FIFO 50`'dedir, yani canlı
  koşuyla aynı öncelikte; R1/R4 yorumu çekirdeğin kesme modeline bağlıdır. `ortam.txt` bu yüzden `uname -v` ve
  `/sys/kernel/realtime` değerini kaydeder.
- Sıra sabit olduğundan ısınma/frekans etkisi hücrelerle karışabilir; sıcaklık/frekans ölçülmez (ortam dosyasına
  okunabilen frekans yöneticisi yazılır).
- Tek koşu, tek kart; tekrar yok. p99, hücre başına ≈ 1400 pencereden hesaplanır (en kötü ≈ 14 pencere).

## Sonuç

### Sonuç (2026-12-16 kart)

**EKSİK** (geçerli karar; sonuç yok, yeniden koşu gerekir). Gerçek O1, kod `b42e3d1`,
`scripts/board_rt_load_check.sh` (16 dk), puanlama `scripts/rt_load_score.py`; kanıt
[`benchmarks/o1_2026-12-16/rt_yuk/`](../../benchmarks/o1_2026-12-16/rt_yuk/OZET.md), özet
[`benchmarks/o1_2026-12-16/OZET.md`](../../benchmarks/o1_2026-12-16/OZET.md). Kural değiştirilmedi.

| Arka uç | R1 | R2 | R3 (win p99 ≤ 42,67 ms, son tarih kaçırma 0) | R4 |
|---|---|---|---|---|
| tidl | geçti | geçti | geçti (11,62 ms) | geçti: Y 11,62 ≤ D 28,60 + 2,86 = 31,46 ms |
| cpu | geçti | geçti | geçti (11,20 ms) | değerlendirilmedi (D geçersiz) |

- Hiçbir kural kalmadı; gerekli hücre `yuk_cpu_varsayilan` geçersiz (G6: yük 65,007 s'de durdu, < 120 s) →
  ön kayıtlı metin gereği **EKSİK**.
- Yük altında TIDL: RT ile win p99 **11,62 ms** (varsayılan 28,60), e2e p99 **33,58 ms** (varsayılan 49,43);
  win max 13,11 ↔ 65,65 ms. CPU + RT: win p99 11,20 ms, e2e p99 33,31 ms.
- Geçersiz hücrenin nedeni (bilgi): IMU bu hücrede baştan nominalin ≈ 2 katı çerçeve verdi (752,4 Hz ↔ ≈ 376,5 Hz;
  `timestamp_reanchors` 2790, diğer hücrelerde 0); örnek zaman damgaları ana makine saatinin ilerisine kaydı, e2e
  her pencerede negatif oldu (p99 −679,88 ms) ve `--seconds 120` = 1406 pencere 59,95 s'de doldu. Donanım nedeni
  belirlenemedi (FIFO olay günlüğü kapalıydı); önceki ve sonraki hücreler normaldi. Özetteki "e2e max 0,00" ölçüm
  değil, sayacın başlangıç değeriydi; bu raporlama kusuru oturumdan sonra `runtime.py`'de düzeltildi (`e2e_max`
  −∞'dan başlar, `e2e_negative` sayılır). Karar ve dosyalar değiştirilmedi; yeniden puanlama yapılmadı (e2e pencere
  başına kaydedilmez ve düzeltme hiçbir G/R koşulunu etkilemez).
- Bilgi: `bosta_tidl_rt` ve `bosta_cpu_rt`'de birer koşu ortası FIFO sıfırlaması (16 / 17 düşen örnek); R1 yalnızca
  `yuk_*_rt` hücrelerine uygulanır, onlarda sıfırlama 0.
- Ön kayıttaki G1–G6 örnek hızını ve e2e işaretini denetlemiyor; bu hücreyi yalnızca G6 dolaylı yakaladı. Böyle bir
  denetim gelecekteki koşular için yeni ön kayıtla eklenebilir; bu koşuya uygulanmaz.

Sonraki adım: matrisin yeniden koşusu (`sudo bash scripts/board_rt_load_check.sh`, ≈ 20 dk). Sıfırlama nedenlerini
görmek için FIFO olay günlüğünün (`TINY_AERO_FIFO_EVENT_LOG=1`) açılması önerilir; açılırsa bu, ölçüm koşulundan bir
sapma olarak "Plandan sapmalar"a yazılır. Varsayılan canlı davranış ve jüri yolu değişmez.

Not (2026-12-17, karar ve kurallar değişmedi): bu oturumda bulunan sürücü kusurları kart dışında düzeltildi ([SENSOR_INTEGRATION.md](../SENSOR_INTEGRATION.md) §6d). Sürücü artık nominalin 1,25 katını aşan FIFO çerçeve hızını ya da 0,5 s'yi aşan zaman çizelgesi öncüsünü sensör arızası sayar (`rate_faults`; FIFO sıfırlaması, `fifo_resets` de artar; algılamadan sonraki veri karantinada geçersiz; 3 ardışık arızada ya da 600 s içinde 3 öncü arızasında `SensorError`, koşu hata ile biter, sürekli 2× hızda simülatörde ≈ 4,6 s'de, sık FIFO taşma sıfırlamasıyla 4,9–12,5 s'de). Yeniden koşuda böyle bir hücre bu yüzden görünür hale gelir (kalıcı arızada koşu hata ile biter ve hücre G kuralıyla geçersiz olur; algılanan geçici arıza `rate_faults`, `fifo_resets` ve geçersiz pencere olarak görünür). Sınırlar (simülatör; [LIMITATIONS.md](../LIMITATIONS.md) md. 33): algılamadan önceki ≈ 0,5–1,8 s'lik veri geçerli kalır, ≈ 0,5 s'den kısa bir 2× geçici hiç algılanmaz, ılımlı kalıcı fazlalıkta etkin eşik 1,25 değil ≈ +%6 (boşaltma 8) / ≈ +%4 (boşaltma 12) öncü sınırıdır. Bunlar ön kayıtlı G1–G6 / R1–R4 metnini değiştirmez ve 2026-12-16 kararı (EKSİK) yeniden puanlanmaz. `rt_load_score.py` `rate_faults` ve `timestamp_reanchors` değerlerini yalnızca bilgi olarak yazar. Düzeltme kartta henüz koşulmadı. (2026-12-18 ek: düzeltme 2026-12-17 yeniden koşusunda kartta çalıştı (`52240e5`); sekiz hücrenin hepsinde `rate_faults` 0, yani algılama kartta tetiklenmedi ve kartta doğrulanmadı; `benchmarks/o1_2026-12-17/rt_yuk/karar.json`).

### Sonuç (2026-12-17 kart, yeniden koşu)

**GEÇTİ** (geçerli karar). Gerçek O1, kod `52240e5` (2026-12-17'deki sürücü düzeltmesi dahil),
`scripts/board_rt_load_check.sh` (`scripts/board_pending.sh` içinden, 16 dk), puanlama `scripts/rt_load_score.py`;
kanıt [`benchmarks/o1_2026-12-17/rt_yuk/`](../../benchmarks/o1_2026-12-17/rt_yuk/OZET.md), özet
[`benchmarks/o1_2026-12-17/OZET.md`](../../benchmarks/o1_2026-12-17/OZET.md). Bu, ön kayıtlı G1–G6 / R1–R4 metniyle
aynen değerlendirilen **yeni bir koşudur**; 2026-12-16 kararı (EKSİK) değiştirilmez ve yeniden puanlanmaz.

| Arka uç | R1 | R2 | R3 (win p99 ≤ 42,67 ms, son tarih kaçırma 0) | R4 |
|---|---|---|---|---|
| tidl | geçti | geçti | geçti (11,66 ms) | geçti: Y 11,66 ≤ D 16,78 + 1,68 = 18,46 ms |
| cpu | geçti | geçti | geçti (11,14 ms) | geçti: Y 11,14 ≤ D 14,64 + 1,46 = 16,10 ms |

- 8/8 hücre geçerli; tüm hücrelerde FIFO sıfırlaması, okuma hatası, düşen örnek, kuyruk taşması ve geçersiz pencere
  0; son tarih kaçırma 0; `rate_faults` ve `timestamp_reanchors` (bilgi) 0.
- Yük altında pencere gecikmesi p99 (varsayılan → sabit + RT): tidl 16,78 → 11,66 ms, cpu 14,64 → 11,14 ms; max
  40,72 → 14,59 / 37,05 → 12,14 ms. Uçtan uca p99: tidl 36,41 → 34,03 ms, cpu 35,36 → 33,62 ms.
- Bilgi (karara girmez): yük altındaki varsayılan hücreler de R1–R3'ü sağladı; çıkarım p99 yük altında varsayılan
  hücrede tidl 3,61 ↔ cpu 2,44 ms; süreç CPU payı bütün hücrelerde %28,9–29,7.
- Yorum sınırları değişmez ("Riskler ve bilinen sınırlar"; [LIMITATIONS.md](../LIMITATIONS.md) md. 33): yük çıkarım çekirdeğini
  boş bıraktığından R4 RT'nin zarar vermediğini sınar, kazancını değil; tek koşu, tek kart; 2026-12-16'da görülen
  ≈ 2 kat çerçeve hızı bu koşuda görülmedi, nedeni hâlâ bilinmiyor.

### Plandan sapmalar

- 2026-12-16: yok. Kart koşusu ön kayıttaki betik ve matrisle yapıldı; ADR-0029 ve ADR-0030 adımları aynı oturumda süre
  nedeniyle atlandı (bu ADR'yi etkilemez).
- 2026-12-17 yeniden koşusu: aynı betik, matris ve kural. Ölçüm kodu 2026-12-16'dan farklıdır: araya sürücünün
  çerçeve hızı denetimi ve yeniden çapalama düzeltmesi girdi (yukarıdaki not; nominal hızda çıktı birebir aynı).
  Önerilen FIFO olay günlüğü betikte açılmaz ve bu koşuda ayrıca açıldığına dair kayıt yoktur. Kurallar ve eşikler
  değişmedi.

### Koşudan önce yapılan ön kayıt düzeltmeleri

Gözden geçirmede bulunan eksikler, **hiçbir koşu yapılmadan** düzeltildi (sonuç görülmeden):

- Uygulama: sabitleme ve `SCHED_FIFO` zaten çalışan iş parçacıklarına da uygulanır, sayıları kaydedilir; G5 bunu
  denetler. Önceki metin "tüm iş parçacıkları" diyordu, oysa ayar yalnızca ana iş parçacığına ve sonradan
  açılanlara geçiyordu.
- G1: R1–R3 ölçülerinden biri eksik ya da sayı değilse hücre geçersiz (EKSİK); önceden bu durum kuralın kalması
  (KALDI) olarak puanlanabiliyordu.
- `ortam.txt`: çekirdek kesme modeli (`uname -v`, `/sys/kernel/realtime`) eklendi; `--rt-priority` > 50 uyarısı.
- `board_pending.sh`: randevu süresi uyarısı ve `--randevu-2saat` bayrağı; sinyal artık çalışan adıma hemen
  iletilir (önceden adım bitene kadar, en çok 45 dk, bekleniyordu).
