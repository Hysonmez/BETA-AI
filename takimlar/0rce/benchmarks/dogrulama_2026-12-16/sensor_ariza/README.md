# ADR-0029 canlı sensör arızası enjeksiyonu: kart dışı sonuçlar (2026-12-15)

**Bu klasördeki hiçbir dosya O1 ölçümü değildir.** Sensör benzetilmiş ICM-20948'dir (kaynak `dryrun-sim:...`).
Enjekte edilen arızalar (donma, kesinti, doyma, jiroskop sapması) **simülasyon verisidir**: örneklere okunduktan
sonra yazılımda eklenir; kaynak `+inject`, günlükte `simule`. Kural: `docs/adr/0029-live-sensor-fault-injection.md`
(koşulardan önce commit edildi).

## Sonuç özeti

| Koşu (ADR adımı) | Ortam | K1 | K2 | K3 önce / sonra | K4 | Karar |
|---|---|---|---|---|---|---|
| 1. benzetici (`benzetici_karar.json`) | `SimClock`, Mac | 4/4 | 4/4 | geçti / geçti | geçti | **GEÇTİ** |
| 2. kuru çalıştırma (`kuru_calistirma_arm64/`) | ARM64 konteyner, `--network none`, gerçek zaman | 3/4 (kesinti kaldı) | 4/4 | KALDI / KALDI | geçti | **KALDI** |
| bilgi: aynı komutun tekrarı (`kuru_calistirma_arm64_tekrar/`) | aynı | 4/4 | 4/4 | geçti / KALDI | geçti | KALDI (karar 2. adımdaki ilk koşudur) |
| bilgi: plan dışı (`kuru_calistirma_mac/`) | Mac, gerçek zaman, aynı anda başka yük | 3/4 (jiroskop kaldı) | 2/4 | KALDI / KALDI | geçti | KALDI |

## Ayrıntılar

- **Benzetici (adım 1):** 4972 pencere, 159340 örnek, 117 örnek kasıtlı atıldı. Donma 2. pencerede `frozen_accel` +
  `frozen_gyro`, `SENSOR_INVALID` 0,19 s sonra; kesintide tampon sıfırlama başlangıç örneğinde, ilk pencerede
  `timestamp_gap`; doyma ilk pencerede `saturation`; jiroskop bayrağı eşik geçişinden 4,395 s sonra (sınır 5,43 s).
  Her arızadan sonra ilk tam arıza-sonrası pencere temiz. Önce/sonra fazlarında 1406 / 1407 pencere, sıfır alarm.
- **ARM64 kuru çalıştırma (adım 2), neden kaldı:** enjeksiyonla ilgisi olmayan, **ana makine zamanlamasından gelen**
  zaman damgası boşlukları. Gerçek zamanlı yoklama sürücüsü (benzetilmiş çip) `--cpus=1.5` konteynerde 32 okumada
  geç kaldı, 37 örnek yuvası düştü (`sensor_stats`); simüle olmayan 60 pencerede `timestamp_gap` (3–5 periyot
  boşluk, sıfırlama yok). Bunlar "önce" fazında 10, "sonra" fazında 27 geçersiz pencere verdi (K3). Kesinti K1'i de
  aynı nedenle kaldı: enjekte kesintiden 0,16 s önce bir ana makine boşluğu durum makinesini zaten
  `SENSOR_INVALID`'e almıştı, bu yüzden başlangıçtan sonraki 2 pencerede yeni bir `SENSOR_INVALID` olayı oluşmadı
  (tampon sıfırlama ve `timestamp_gap` beklendiği gibi görüldü). Jiroskop bayrağı eşikten 4,405 s sonra.
- **Tekrar (bilgi):** K1, K2, K4 ve "önce" geçti; "sonra" fazında 22 geçersiz pencere (aynı neden: 25 geç okuma,
  30 düşen yuva, simüle olmayan 47 pencerede `timestamp_gap`). Jiroskop bayrağı eşikten 4,411 s sonra.
- **Mac (plan dışı, bilgi):** ARM64 koşusuyla aynı anda; 521 geç okuma, 1247 düşen yuva, 71 tampon sıfırlama.
  Jiroskop bayrağı 5,648 s (sınır 5,43 s): geçersiz pencereler sapma izleyicisini beslemez, gecikme büyür.

## Yorum

Enjeksiyon yolu ve kapı benzeticide ön kayıtlı kuralı geçti. Gerçek zamanlı kuru çalıştırmada kural, ön kayıtta
öngörülmeyen bir şey yakaladı: benzetilmiş çipin gerçek zamanlı yoklaması paylaşılan/sınırlı CPU'da dinlenmede
bile zaman damgası boşluğu üretiyor ve doğrulayıcı bunu doğru biçimde `timestamp_gap` olarak işaretliyor. Bu,
enjeksiyon kodunun hatası değildir; ama ADR-0029'un "kart dışı kapı geçmeli" koşulu ARM64 kuru çalıştırmada
**sağlanmadı**. Kartta yoklama kipinde dinlenme verisi yalnızca 20 s'lik koşulardan biliniyor
(`benchmarks/o1_2026-12-11/`, 234 pencere, hepsi boşta); 120 s'lik fazlarda boşluk olup olmayacağı kart koşusuyla
görülecek.

## İnceleme sonrası notlar

- Kesinti için puanlamadaki başlangıç, boşluktan sonra teslim edilen ilk örnektir (`stimulus` kaydı); gerçek
  etkinleşme 12 periyot (≈ 32 ms) öncedir ve bu günlüklerde kayıtlı değildir. "Tampon sıfırlama başlangıçtan en çok
  1 periyot uzakta" alt koşulu bu yüzden tanım gereği sağlanır. Yeni günlüklerde `fault_t_on` alanı bunu kaydeder
  (bilgi amaçlı; karar kuralı değişmedi). Ayrıntı: ADR-0029 "Plandan sapmalar".
- Commit kaydı: `kuru_calistirma_arm64*/ortam.txt` "git: bilinmiyor" yazar (konteynerde `.git` yok);
  `benzetici.jsonl.gz` ve `benzetici_karar.json` commit ya da zaman içermez. "Koşular `1c677ba` ile" ifadesi zaman
  sırasına dayanır; yalnızca `kuru_calistirma_mac/ortam.txt` commit'i kaydeder.
- Dört günlük güncel kodla yeniden puanlandı: kararlar ve tüm alanlar (`gunluk` dosya adı dışında) aynı.
- Yukarıdaki "yalnızca 20 s'lik koşulardan biliniyor" ifadesi eksiktir: O1'de 15 dakikalık yoklama kipi TIDL
  dinlenme testi de var (`benchmarks/o1_2026-12-11/dayaniklilik_15dk/`, `docs/LIMITATIONS.md` md. 28): 255 pencere
  (%2,4) `timestamp_gap` ile geçersiz, 54 `SENSOR_INVALID` bölümü, aralar 2,7–55 s. Kartta temiz bir 120 s'lik
  dinlenme fazı, dolayısıyla K3'ün geçmesi beklenmez.

## Dosyalar

- `benzetici.jsonl.gz`, `benzetici_karar.json`: adım 1 (`python3 scripts/sensor_fault_gate.py simulate --seed 0`).
- `kuru_calistirma_arm64/`, `kuru_calistirma_arm64_tekrar/`: `bash scripts/board_sensor_fault_check.sh --dry-run`
  (`scripts/arm64/run_arm64_validation.sh` ile, imaj `tiny-aero-arm64:ubuntu2204`, `--network none`); günlük,
  konsol, karar, zaman çizelgesi, ortam.
- `kuru_calistirma_mac/`: plan dışı Mac koşusunun günlüğü, kararı ve ortamı.
