# ADR-0029: Canlı sensör arızası enjeksiyonu (ön kayıt)

- Durum: Kabul; sonuç **kısmen olumsuz**: benzeticide (adım 1) GEÇTİ, ARM64 kuru çalıştırmada (adım 2) KALDI
  (ana makine zamanlamasından gelen dinlenme boşlukları; ayrıntı "Sonuç"). Kart koşusu 2026-12-17: **KALDI** (K1, K2, K4
  geçti; K3 dinlenmede `timestamp_gap` yüzünden kaldı; "Sonuç (2026-12-17 kart)"). FIFO ile yeni kart koşusu
  2026-12-18 (ADR-0034 A): **KALDI** (K1, K2, K4 ve K3 "önce" geçti; K3 "sonra" 1 tampon sıfırlaması yüzünden kaldı,
  geçersiz pencere 0; "Sonuç (2026-12-18 kart, FIFO)"). Ön kayıt
  (2026-12-15): bu belge, kuralı yargılayacak hiçbir koşu (benzetici, kuru çalıştırma, kart)
  yapılmadan önce commit edildi. "Karar" bölümü sonuçlar görüldükten sonra değiştirilmez; sapma olursa "Sonuç"
  bölümündeki "Plandan sapmalar"da gerekçesiyle yazılır.
- İlgili: [ADR-0013](0013-remote-board-demo.md) (uyarım kontrol dosyası, `+inject` etiketi),
  [ADR-0014](0014-service-mode.md) (canlı akış), doğrulayıcı `src/tiny_aero/preprocessing.py`, jiroskop sapma
  izleyicisi `src/tiny_aero/health.py`.
- Sonuç dosyaları (kart dışı): `benchmarks/dogrulama_2026-12-16/sensor_ariza/`. Kart (sonra):
  `benchmarks/o1_<tarih>/sensor_ariza/`.

## Bağlam ve dürüst çerçeve

Kural tabanlı doğrulayıcının (donma `frozen_*`, zaman damgası boşluğu `timestamp_gap`, doyma `saturation`),
akış pencereleyicisinin boşlukta tampon sıfırlamasının ve jiroskop sapma izleyicisinin (`gyro_bias_drift`)
çalıştığı bugüne kadar yalnızca birim testlerde ve `synth --mode freeze|dropout|saturation|bias` ile, yani
tümüyle yapay akışlarda gösterildi. Kartta, gerçek IMU akışı üzerinde hiç denenmedi: kartta dinlenmede bu
nedenlerin hiçbiri tetiklenmedi (ör. `benchmarks/o1_2026-12-15/sensor_chain/rest_dlpf_ozet.json`: 600 s, 7031
pencere, 0 geçersiz).

Bu ADR, gerçek IMU örneklerine okunduktan **sonra yazılımda** dört arıza ekleyen bir enjeksiyon yolu ve bunu
önceden yazılmış bir kuralla puanlayan bir kapı tanımlar. **Enjekte edilen her şey simülasyon verisidir**
(düzenleyici kuralı: "simülasyon verisi olduğunu belirtmek"): kaynak kimliği `<sensör>+inject`, enjekte edilen her
örnekte `meta["injected"]=True`, `meta["simule"]=True`, `meta["fault"]=<tür>`; günlükte her `stimulus` kaydında
`"simule": true` ve `"fault"`, enjeksiyon koşusundaki her `window` kaydında `"simule"` (pencerede enjekte örnek
varsa true) ve `"inject_samples"` alanı bulunur. Bu bir fiziksel sensör arızası değildir ve hiçbir yerde öyle
sunulmaz; gösterilen şey, gerçek akışa enjekte edilen bilinen bir bozulmanın **izleme hattı tarafından doğru
nedenle ve doğru gecikmeyle yakalandığı**dır.

## Genel kurallar

- **Jüri yolu değişmez.** `model/`, `test-seti/`, `degerlendir.sh`, `olcum/`, varsayılan canlı davranış, varsayılan
  alarmlar, varsayılan sensör zinciri ve arka uç politikası değişmez. Yeni davranış yalnızca
  `live --stimulus inject-*` ile açılır; günlüğe eklenen alanlar/kayıtlar (`simule`, `inject_samples`, `fault`,
  `window_reset`) yalnızca kaynak kimliği `+inject` içeren koşularda yazılır.
- **Test kümesi kullanılmaz.** Bu çalışma hiçbir etiketli veri okumaz.
- Kart kuralları: `/boot` ve imaj değişmez, paket kurulmaz, sistem ayarı değişmez; yazılan tek geçici dosya
  `/tmp`'deki uyarım kontrol dosyasıdır ve çıkışta silinir.

## Karar (protokol, değiştirilmez)

### Enjeksiyon türleri (`src/tiny_aero/stimulus.py`, `InjectingProvider`)

Sabitler kodda tanımlıdır; değerleri burada sabitlenir. Pencere 128 örnek, örnekleme 375 Hz (nominal periyot
2,667 ms), adım 32 örnek (85,3 ms), pencere süresi 341,3 ms; pencereleyici `max_dt = 5 × periyot = 13,33 ms`,
doğrulayıcı boşluk eşiği `3 × periyot = 8,0 ms`, donma eşiği 25 özdeş vektör.

| Tür (`--stimulus` / kontrol komutu) | Ne yapar | Gerekçe (kod anlamı) |
|---|---|---|
| `inject-freeze` / `on freeze` | Etkinleşmeden önceki son örneğin 6 kanal değerini tekrarlar; zaman damgaları gerçek akıştan ilerler | 25 özdeş vektör → `frozen_accel` ve `frozen_gyro` (sert) |
| `inject-dropout` / `on dropout` | Etkinleşince 12 örnek atar (boşluk 13 periyot = 34,7 ms > `max_dt` → tampon sıfırlanır); sonra her 29 örnekte 3 örnek atar (boşluk 4 periyot = 10,7 ms, 8,0 ile 13,33 ms arasında → sıfırlama yok, `timestamp_gap`) | Uzun boşluk pencereleyicinin sıfırlamasını, kısa boşluklar doğrulayıcının `timestamp_gap` nedenini gösterir (uzun boşluk tek başına `timestamp_gap` üretemez, çünkü tampon boşluğu hiç pencereye almaz) |
| `inject-saturate` / `on saturate` | İvme z eksenini tam ölçeğe kırpar: ham +32767 kod (±8 g) → 78,45 m/s² | Eşik 8 g × 0,995 = 78,06 m/s² → `saturation` (yumuşak; pencere geçerli kalır). Jiroskop doyurulmaz: doyma yumuşak nedendir, sabit doymuş jiroskop penceresi boşta sayılıp sapma izleyicisini kirletirdi |
| `inject-gyro-drift` / `on gyro-drift` | Jiroskop x eksenine 0,2 °/s/s rampa ekler (etkinleşmeden beri geçen süre × 0,2 °/s) | 1 °/s sınırı (`bias_limit_dps`) 5 s'de geçilir; 15 s'de 3 °/s (< 5 °/s mutlak sınır); pencere içi rampa AC'si 0,2 × 0,341 / √12 ≈ 0,02 °/s, boşta kapısının (0,0205 rad/s = 1,17 °/s) çok altında, pencereler boşta kalır |

`--stimulus` ile verilen tür varsayılandır; enjeksiyon koşusunda kontrol dosyasına `on <arıza>` yazılırsa o komut
o arızayı uygular (tek koşuda dört arıza). Öz-test koşusunda `on <arıza>` geçersiz komuttur (yok sayılır).

### Zaman çizelgesi (tek canlı koşu; `scripts/sensor_fault_gate.py timeline`)

| Faz | Süre |
|---|---|
| dinlenme (önce), ilk pencereden itibaren | 125 s |
| `on freeze` / `off` | 3 s / 10 s |
| `on dropout` / `off` | 3 s / 10 s |
| `on saturate` / `off` | 3 s / 10 s |
| `on gyro-drift` | 15 s |
| `off` → temizlenme + dinlenme (sonra) + pay | C + 120 s + 5 s = 246 s (yukarı yuvarlı) |

C = `drift_horizon_s` + pencere süresi + 2 × adım = 120 + 0,341 + 0,171 = 120,51 s. Gerekçe: sapma kuralı son
`drift_horizon_s` saniyedeki boşta pencere ortalamalarının eğimidir; rampanın son örneğini içeren pencere
(durmadan en çok bir pencere süresi sonra biten) geçmişten `drift_horizon_s` sonra çıkar (+ seyreltme ve karar
ızgarası payı). Sapma EWMA'sı (τ = 5 s) 3 °/s'den 1 °/s altına 5 × ln 3 ≈ 5,5 s'de iner, yani C'nin içinde kalır.

### Kural (her biri geçmeli; `scripts/sensor_fault_gate.py score`)

"Başlangıçtan sonraki k. pencere": bitiş zamanı (`t_mono`) arıza başlangıcına (o arızanın etkin `stimulus`
kaydının `t_mono`'su) eşit ya da sonra olan pencerelerin sırasıyla k.'sı. "Duruştan sonraki k. pencere": nominal ilk
örnek zamanı (`t_mono − 127/375`) duruşa (sonraki `stimulus` kaydı) eşit ya da sonra olan pencerelerin k.'sı.

**K1. Her arıza beklenen nedene beklenen sürede ulaşır.**

- donma: başlangıçtan sonraki ilk **2** pencereden birinde hem `frozen_accel` hem `frozen_gyro`; ve
  `SENSOR_INVALID` olayı en geç 3. pencerenin bitişinde. Gerekçe: 1. pencerede ≥ 1, 2. pencerede ≥ 33 tekrarlı
  örnek vardır (≥ 25 gerekir); durum makinesi 2 ardışık geçersiz pencerede `SENSOR_INVALID`'e geçer.
- kesinti: başlangıçtan en çok 1 periyot uzakta bir `window_reset` kaydı (tampon sıfırlama ilk boşlukta);
  başlangıçtan sonraki **1.** pencerede `timestamp_gap`; `SENSOR_INVALID` en geç 2. pencerenin bitişinde. Gerekçe:
  sıfırlamadan sonraki ilk pencere 128 yeni örnektir ve her 29 örnekte bir kısa boşluk içerir.
- doyma: başlangıçtan sonraki **1.** pencerede `saturation`. Gerekçe: bitişi başlangıçtan sonra olan ilk pencere
  ilk doymuş örneği içerir.
- jiroskop sapması: eşik geçişi t_c = başlangıç + 1,0 / 0,2 = başlangıç + 5 s. `gyro_bias_drift` başlangıçta
  etkin değildir ve başlangıç ≤ t_bayrak ≤ t_c + T olacak biçimde etkinleşir; T = `bias_tau_s` + pencere süresi
  + adım = 5 + 0,341 + 0,085 = **5,43 s**. Gerekçe: birinci dereceden EWMA bir rampayı kararlı durumda τ kadar
  geriden izler; pencere ortalaması pencere bitişinden en çok bir pencere süresi eskidir; karar adım ızgarasında
  verilir. Sapma eğimi kuralı daha erken tetiklerse geçerlidir. Arıza süresi (t_c − başlangıç) + T'den kısaysa
  sonuç "belirsiz" sayılır ve geçmez.

**K2. Arıza durunca geçerli pencereler en çok 3 pencerede döner.** Donma, kesinti ve doyma için duruştan sonraki
ilk 3 pencereden en az biri geçerli ve nedensizdir (`issues` boş). Jiroskop sapması için duruştan sonraki ilk 3
pencereden en az biri geçerlidir (bayrağın sönmesi K3'te "sonra" fazında denetlenir).

**K3. Dinlenmede sıfır sensör alarmı.** "Önce" fazı [ilk başlangıç − 120 s, ilk başlangıç) ve "sonra" fazı
[son duruş + C, son duruş + C + 120 s]; ikisi de pencerelerle kaplanmalıdır (ilk pencere bitişi ≤ faz başı,
son pencere bitişi ≥ faz sonu). Fazda sensör alarmı: geçersiz pencere, `SENSOR_INVALID` olayı, `window_reset`
kaydı ya da herhangi bir anda etkin `gyro_bias_drift` (`health_event` geçişleri ve `health` anlık görüntülerindeki
`sensor_flags`). Yumuşak nedenler (`excessive_jitter`, `saturation`, `sensor_flag_partial`) raporlanır, alarm
sayılmaz.

**K4. Etiket.** Koşudaki her `window` kaydının kaynağı `+inject` içerir; nominal aralığı bir arıza aralığıyla bir
periyottan fazla örtüşen her pencerede `simule = true`; ilk başlangıçtan önce biten ve "sonra" fazındaki
pencerelerde `simule = false` (gerçek veri, etiketsiz olmamalı ama simüle de sayılmamalı). Plan denetimi: dört
arıza da tam bir kez uygulanmıştır.

Karar: K1–K4 hepsi geçerse **GEÇTİ** (çıkış kodu 0), yoksa **KALDI** (1); günlük okunamazsa 2.

### Koşular ve sıra

1. Kart dışı benzetici (hızlı; `SimClock` + benzetilmiş ICM-20948 + gerçek sürücü + jüri modeli CPU'da):
   `python3 scripts/sensor_fault_gate.py simulate --out <log>` sonra `score`. Kapı geçmeli.
2. Kuru çalıştırma (gerçek zamanlı CLI yolu, benzetilmiş çip; ARM64 konteynerinde, `--network none`):
   `bash scripts/board_sensor_fault_check.sh --dry-run`. Kapı geçmeli.
3. Kart (O1, sonra; ≤ 15 dk, kart masada hareketsiz): `sudo bash scripts/board_sensor_fault_check.sh`. Kartta
   geçerse "dört enjekte arıza gerçek IMU akışında doğru nedenle yakalandı" denebilir; kaynak `dryrun-sim:`
   içeriyorsa sonuç kart sonucu sayılmaz.

Eşikler ilk tam çizelge değerlendirmesinden (1. adım) önce yalnızca kod anlamından gerekçeyle düzeltilebilir; böyle
bir düzeltme ayrı commit'le ve "Plandan sapmalar"da yazılır. Sonuç görüldükten sonra eşik değişmez; kod hatası
düzeltilirse koşu yinelenir ve iki sonuç da yazılır.

## Sonuç

Kart dışı, 2026-12-15; dosyalar `benchmarks/dogrulama_2026-12-16/sensor_ariza/` (README orada). Hiçbiri kart
ölçümü değildir; enjekte arızalar simülasyon verisidir.

| Koşu | K1 | K2 | K3 önce / sonra | K4 | Karar |
|---|---|---|---|---|---|
| 1. benzetici (`SimClock`) | 4/4 | 4/4 | geçti / geçti | geçti | **GEÇTİ** |
| 2. ARM64 kuru çalıştırma (gerçek zaman, `--network none`) | 3/4 | 4/4 | KALDI / KALDI | geçti | **KALDI** |

- **Adım 1:** donma 2. pencerede `frozen_accel` + `frozen_gyro`; kesintide tampon sıfırlama başlangıç örneğinde
  ve ilk pencerede `timestamp_gap`; doyma ilk pencerede `saturation`; jiroskop bayrağı eşik geçişinden 4,395 s
  sonra (sınır 5,43 s; analitik beklenti τ'lu EWMA gecikmesi + yarım pencere ≈ 4,4 s). Önce/sonra fazlarında
  sıfır alarm.
- **Adım 2, neden kaldı:** enjeksiyondan bağımsız zaman damgası boşlukları. Benzetilmiş çipi gerçek zamanlı yoklayan
  sürücü `--cpus=1.5` konteynerde 32 kez geç kaldı, 37 örnek yuvası düştü; simüle olmayan 60 pencerede
  `timestamp_gap` → "önce" fazında 10, "sonra" fazında 27 geçersiz pencere (K3). Kesinti K1'i de bu yüzden kaldı:
  enjekte kesintiden 0,16 s önce bir ana makine boşluğu durum makinesini zaten `SENSOR_INVALID`'e almıştı; kural
  "başlangıçtan sonra yeni `SENSOR_INVALID` olayı" istediği için olay sayılmadı (tampon sıfırlama ve
  `timestamp_gap` görüldü). Donma, doyma, jiroskop (4,405 s) ve K2, K4 geçti.
- Kart dışı kapı koşulu ("ARM64 kuru çalıştırmada geçmeli") **sağlanmadı**. Eşikler değiştirilmedi.
- Kart: yapılmadı (kart yok). Komut hazır: `sudo bash scripts/board_sensor_fault_check.sh`. Kartta yoklama kipinde
  dinlenme yalnızca 20 s'lik koşulardan biliniyor; 120 s'lik fazlarda boşluk olup olmayacağını kart gösterir.
  Adım 2 geçmediği için kart sonucu, geçse bile, "kart dışı kapıdan geçmiş" bir sonuç olarak sunulmaz.

### Sonuç (2026-12-17 kart)

**KALDI** (çıkış 1). Gerçek O1, kart hareketsiz, kod `52240e5`, `scripts/board_sensor_fault_check.sh`
(`scripts/board_pending.sh` içinden, 7 dk); kanıt [`benchmarks/o1_2026-12-17/sensor_ariza/`](../../benchmarks/o1_2026-12-17/sensor_ariza/OZET.md)
(`karar.json`), özet [`benchmarks/o1_2026-12-17/OZET.md`](../../benchmarks/o1_2026-12-17/OZET.md). Enjekte arızalar
yine **simülasyon verisidir** (gerçek IMU örneklerine okunduktan sonra yazılımda eklendi; kaynak `+inject`, günlükte
`simule`). Kural ve eşikler değiştirilmedi.

| K1 | K2 | K3 önce / sonra | K4 | Karar |
|---|---|---|---|---|
| 4/4 | 4/4 | KALDI / KALDI | geçti | **KALDI** |

- K1, K2, K4: dört arızanın dördü zamanında `SENSOR_INVALID` / bayrakla yakalandı (`karar.json`: donma başlangıçtan 0,20 s,
  kesinti 0,47 s sonra `SENSOR_INVALID`, kesintide ilk pencerede `timestamp_gap`, doyma ilk pencerede `saturation`,
  jiroskop bayrağı eşik geçişinden 4,509 s sonra, sınır 5,43 s);
  her arızadan sonra 1 pencerede dönüş.
- K3: arızalardan önceki 120 s'de 141 geçersiz pencere / 36 `SENSOR_INVALID` olayı, sonraki 120 s'de 27 / 7; neden
  `timestamp_gap`. Koşu boyunca sürücü 4.751 örnek kaybı, 4.518 geç ve 10.859 yinelenen örnek saydı, FIFO sıfırlama 0.
  Bu, betiğin kullandığı okuma kipinin (FIFO değil) örnek kaçırmasıyla uyumlu bir ön değerlendirmedir; kesin neden
  incelenmedi. "Plandan sapmalar"daki inceleme notunun öngördüğü gibi kartta K3 geçmedi.
- Adım 2 (kuru çalıştırma) geçmediği için bu kart koşusu, K3 geçseydi bile, "kart dışı kapıdan geçmiş" bir sonuç
  olarak sunulmayacaktı. Kart sonucu enjeksiyon yolunun gerçek IMU akışında doğru nedeni bulduğunu (K1, K2) gösterir;
  dinlenmede yanlış sensör alarmı olmadığını göstermez.

### Sonuç (2026-12-18 kart, FIFO)

Yeni bir koşudur; 2026-12-17 kararı (yukarıda) aynen kayıtlı kalır ve bu koşuyla değişmez. ADR-0034 kart kabul
protokolünün A bölümü olarak `scripts/board_fifo_default_check.sh` içinden `scripts/board_sensor_fault_check.sh`
aynen koşuldu (zaman çizelgesi, enjeksiyonlar, puanlayıcı ve K1–K4 değişmeden); tek fark okuma kipidir: o günkü CLI
varsayılanı `fifo` (günlükte `identity.imu_read_mode`). Gerçek O1, kart hareketsiz, kod `7898ee5`, 7 dk; kanıt
[`benchmarks/o1_2026-12-18/fifo_varsayilan/sensor_ariza/`](../../benchmarks/o1_2026-12-18/fifo_varsayilan/sensor_ariza/OZET.md)
(`karar.json`). Enjekte arızalar yine **simülasyon verisidir**.

| Koşu | Okuma kipi | K1 | K2 | K3 önce / sonra | K4 | Karar |
|---|---|---|---|---|---|---|
| 2026-12-17 kart | poll | 4/4 | 4/4 | KALDI / KALDI | geçti | **KALDI** |
| 2026-12-18 kart | fifo | 4/4 | 4/4 | geçti / KALDI | geçti | **KALDI** |

- K3 "önce" (1.408 pencere): geçersiz pencere 0, `SENSOR_INVALID` 0, tampon sıfırlama 0 → geçti.
- K3 "sonra" (1.405 pencere): geçersiz pencere 0, `SENSOR_INVALID` 0, **tampon sıfırlama 1** → KALDI. Bu tek
  `window_reset` fazın ≈ 10,6. saniyesinde bir FIFO sıfırlamasıyla geldi (koşunun sürücü sayaçları: FIFO sıfırlama 1,
  kayıp 16, geç 1, okuma hatası 0, hız arızası 0). K3 her `window_reset`'i sensör alarmı sayar; kural gevşetilmez.
- Yoklama kipindeki 2026-12-17 koşusuyla karşılaştırma (bilgi): "önce" 141 → 0, "sonra" 27 → 0 geçersiz pencere;
  karar yine KALDI'dır, çünkü K3 sıfırlamayı da alarm sayar.

### Öğrenilen (sonraki ADR için, bu kararı değiştirmez)

- K1'deki `SENSOR_INVALID` koşulu durum makinesinin arıza başında geçerli durumda olduğunu varsayıyordu; "başlangıçta
  ya zaten `SENSOR_INVALID` ya da N pencere içinde geçiş" daha doğru bir tanım olurdu.
- K3 "sıfır sensör alarmı" gerçek zamanlı benzetici ortamında ana makine yüküne duyarlı; kuru çalıştırma kapısı
  için ya CPU ayrılmış bir ortam ya da önceden yazılmış bir zemin-boşluk payı gerekir.

## Plandan sapmalar

- **Uygulama düzeltmesi (değerlendirmeden önce):** ilk birim testi kesinti boşluğunun ADR'deki değerden bir periyot
  uzun olduğunu gösterdi (etkin örnek de atılıyordu: 13 + 1). Kod ADR'ye uyduruldu (12 / 3 örnek atılır, boşluk 13 /
  4 periyot); eşik değişmedi. Tam çizelge değerlendirmesi bu düzeltmeden sonra yapıldı.
- **Bilgi amaçlı ek koşular (karara girmez):** adım 2 aynı komutla bir kez daha koşuldu
  (`kuru_calistirma_arm64_tekrar/`: K1 4/4, K2 4/4, K4 geçti, "önce" geçti, "sonra" 22 geçersiz pencereyle KALDI;
  yine ana makine boşlukları). Ayrıca plan dışı bir Mac gerçek zamanlı koşusu ARM64 koşusuyla aynı anda yapıldı
  (`kuru_calistirma_mac/`: 1247 düşen yuva, KALDI; jiroskop bayrağı 5,648 s, çünkü geçersiz pencereler sapma
  izleyicisini beslemez). Karar adım 2'nin ilk koşusudur.
- **Koşulardan sonra yalnızca tip düzeltmesi:** koşular `1c677ba` kodu ile yapıldı; sonra mypy tabanı için iki satır
  tip daraltması eklendi (`3811150`: donma tutulan örneği ve `stimulus` kaydındaki `fault` alanı için `None`
  denetimi). Etkin bir donmada tutulan örnek her zaman doludur; davranış değişmez, koşular yinelenmedi.
- **İnceleme sonrası notlar (koşular ve karar değişmez):**
  - *Kesinti başlangıcı:* puanlamada kesintinin "başlangıcı", `stimulus` kaydının `t_mono`'sudur; bu kayıt
    boşluktan SONRA teslim edilen ilk örnekle yazılır. Gerçek etkinleşme anı (atlanan ilk örnek) bundan 12 periyot
    (≈ 32 ms) öncedir ve arşivlenen günlüklerde kayıtlı değildir. Aynı örnek tampon sıfırlamasını da tetiklediği
    için K1'deki "sıfırlama başlangıçtan en çok 1 periyot uzakta" koşulu tanım gereği sağlanır (arşivdeki tüm
    koşularda fark 0); bu alt koşul bağımsız bir kanıt değildir. K1/K2/K4'ün kesinti ölçümleri bu kaydırılmış
    başlangıçtan yapılmıştır. K1 kuralı değiştirilmedi. Bundan sonraki enjeksiyon günlüklerinde `stimulus` kaydı
    ek olarak `fault_t_on` (gerçek etkinleşme anı) taşır; `score` bunu yalnızca bilgi amaçlı
    `gercek_baslangic_t` / `baslangic_kaymasi_s` olarak yazar, karara katmaz. Arşivdeki dört günlük güncel kodla
    yeniden puanlandığında `karar.json` dosyaları (`gunluk` dosya adı dışında) birebir aynı çıktı.
  - *Bağlam'daki 600 s dinlenme kanıtı FIFO kipindedir:* `rest_dlpf_ozet.json` koşusu donanım FIFO okuma kipiyle
    yapıldı (konsol: "IMU read mode: fifo"; 2 FIFO sıfırlaması, 33 düşen örnek). Kart betiği ise jürinin
    varsayılan yoklama kipini kullanır; adım 2'yi kaldıran zamanlama boşlukları da bu kiptedir. Yoklama kipinde
    120 s'lik dinlenme kartta hiç ölçülmedi; kart K3 sonucu gerçekten açıktır, temiz bir sonuç beklenmemelidir.
  - *Commit kaydı eksik:* "koşular `1c677ba` ile yapıldı" ifadesi zaman sırasına dayanır (ARM64 koşusu
    19:56:45Z'de, `1c677ba` commit'inden 40 s sonra başladı), arşiv dosyalarına değil. ARM64 konteynerinde `.git`
    olmadığı için `ortam.txt` "git: bilinmiyor" yazar; benzetici günlüğü ve karar dosyası commit ya da zaman
    içermez; yalnızca plan dışı Mac koşusu `git: 1c677ba` kaydeder. Adım 1'in uygulama commit'inden sonra
    yapıldığı dosyalardan gösterilemez. Sonraki koşular için: `ortam` ve `simulate` önce `TINY_AERO_GIT_SHA`
    ortam değişkenini okur (konteynere geçirilebilir), `simulation` kaydı artık `git` ve `utc` alanlarını yazar.
  - *Kart betiği:* kartta (kuru çalıştırma değilken) `ortam` adımı geçmezse (root değil ya da `/dev/spidev0.3`
    yok) betik canlı koşuyu başlatmadan kod 1 ile çıkar; çıkışta arka plan süreçlerinin çocukları (zaman
    çizelgesinin bekleyen `sleep`'i) da durdurulur.
  - *Kartta yoklama kipi dinlenme kanıtı:* Sonuç'taki "yalnızca 20 s'lik koşulardan biliniyor" ifadesi eksiktir.
    O1'de 15 dakikalık yoklama kipi TIDL dinlenme testi de var (`benchmarks/o1_2026-12-11/dayaniklilik_15dk/`,
    `docs/LIMITATIONS.md` md. 28): 255 pencere (%2,4) `timestamp_gap` ile geçersiz, 54 `SENSOR_INVALID` bölümü,
    aralar 2,7–55 s. Bu sıklıkta her 120 s'lik faza en az bir bölüm düşer; kartta K3'ün geçmesi beklenmez.
