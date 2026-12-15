# ADR-0029: Canlı sensör arızası enjeksiyonu (ön kayıt)

- Durum: Ön kayıt (2026-12-15). Bu belge, kuralı yargılayacak hiçbir koşu (benzetici, kuru çalıştırma, kart)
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

(Henüz koşu yok.)

## Plandan sapmalar

(Yok.)
