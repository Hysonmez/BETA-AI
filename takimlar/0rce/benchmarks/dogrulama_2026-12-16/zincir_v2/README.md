# ADR-0027 kart dışı sonuçlar: sensör zinciri v2 (`ardupilot-1125`)

Ön kayıt: [`docs/adr/0027-sensor-chain-v2.md`](../../../docs/adr/0027-sensor-chain-v2.md) (commit `b4fd77d`,
uygulamadan ve ölçümden önce). Kod: commit `e5215cf`. **Buradaki hiçbir sayı O1 kart ölçümü değildir:** hepsi
register haritası simülatöründe (`SimIcm20948`) üretildi. Test seti ve test uçuşları kullanılmadı; `model/`,
`test-seti/`, `degerlendir.sh` ve varsayılan zincir (`dlpf`) değişmedi.

| Dosya | İçerik |
|---|---|
| `e1_testleri.txt` | E1 bit eşitliği + v2 birim testleri (26 test), geliştirme Mac'i |
| `profil_mac.json` | E2 profil, geliştirme Mac'i (arm64, macOS, Python 3.10.16) |
| `profil_arm64.json` | E2 profil, ARM64 konteyner (Neoverse-N1, Ubuntu 22.04, Python 3.10.12, `--cpus 1.5`, `--network none`); konteynerde `.git` olmadığı için `git_commit` "unknown": senkronlanan çalışma ağacı `e5215cf` idi (betik artık `--git-commit` ve `src_tree_sha256` yazar; bu dosya o değişiklikten önce üretildi) |
| `kuru_calistirma_arm64/` | `scripts/board_chain_v2_check.sh --dry-run`, aynı ARM64 konteynerde: günlük, `OZET.md`, `karar.json`, `secim.json`, `ortam.txt` |

## E1: bit eşitliği (kapı) — geçti

v2 (hızlı boşaltma + kaynaşık yol) ile v1 (ADR-0023 sürücüsü + `ChainFilter.push`) aynı simülatör tohumuyla
**birebir aynı** çıkışı verdi: her çıkış örneğinde 6 eksen değeri (fark 0; ön kayıttaki sınır 1e-12), zaman damgası,
`valid`, `seq`, `source`, meta; sarıcı ve sürücü sayaçları ve zincirin yeniden başlatma sayaçları da aynı.
Kapsanan durumlar (`tests/test_chain_v2.py`, 26/26 geçti):

- 3 tohum × 20 s dinlenme (1125 Hz, 7500 çıkış örneği);
- 0–4 ms rastgele ana makine gecikmesi + 80 ms'lik duraklamalar (FIFO taşması, sıfırlama, kayıp çerçeve),
  `ardupilot-1125` ve `ardupilot-375`;
- okuma hatası (yarım okunan FIFO), yarım yazılmış çerçeve, hizası kaymış FIFO;
- doyan (ivme / jiroskop) ve ölü (0x00 / 0xFF) çerçeveler;
- %4 yavaş yonga saati (zaman damgası yeniden çapalaması);
- öz-test 8 Hz kare dalga (etiketler);
- boşaltma aralığı 4 ve 12 çerçeve, olay günlüğü açık;
- `ChainFilter.push_burst` = `push` döngüsü, rastgele işaretli akışlarda (her iki zincir).

ARM64 konteynerde pytest kurulu olmadığı için E1 testleri orada çalıştırılmadı; profil betiği her tekrarda v1 ve v2
çıkışlarının son örneğini ve sağlama toplamını karşılaştırır: ARM64'te de 5/5 aynı (`same_output_v1_v2: true`).

Sonuç: E1 geçtiği için ADR-0023 öykünme kural 1 sonucu (gerçek veri F1 0,9031) v2 için de geçerlidir.

Kapsam sınırı: meta eşitliği simülatörde geçerlidir; orada `TEMP_OUT` hep 0 okunur (sıcaklık sabit) ve `SimClock`
aktarım sırasında ilerlemez. Kartta v2'nin `temp_c` değeri en çok saniyede bir yenilenir ve çerçevelerden önce
okunur (v1 her boşaltmada çerçevelerden sonra okur), bu yüzden meta farklı olabilir; sayım okumasının zaman
penceresi de v2'de durum + sayım (+ sıcaklık) aktarımını kapsadığı için biraz daha geniştir. `temp_c`'yi aşağı
akışta okuyan yoktur.

## E2: profil (bilgi amaçlı; simülatör, kart ölçümü değildir)

`python3 scripts/chain_v2_profile.py --seconds 60 --repeats 5`: 60 s'lik çip zamanı (67.500 giriş örneği), v1 ve v2
sırayla, 5 tekrar, ortanca. "CPU" = okuma döngüsünü çalıştıran iş parçacığının CPU süresi, simüle veri yolunun
içinde geçen süre çıkarılmış (simülatörün kendi maliyeti; kartta bunun yerine spidev `ioctl`'ü vardır).

| Ortam | v1 µs / giriş örneği | v2 µs / giriş örneği | v2 / v1 | `ioctl` / giriş örneği v1 → v2 | SPI aktarımı / giriş örneği v1 → v2 |
|---|---|---|---|---|---|
| Geliştirme Mac'i (arm64) | 7,69 | 3,10 | 0,403 | 0,500 → 0,250 | 0,500 → 0,376 |
| ARM64 konteyner (Neoverse-N1) | 14,92 | 6,04 | 0,405 | 0,500 → 0,250 | 0,500 → 0,376 |

- Python tarafındaki iş, giriş örneği başına yaklaşık 2,5 kat azaldı (iki ortamda aynı oran).
- Simüle veri yolunun içindeki süre de sayılırsa (`cpu_total_us_per_input`) oran Mac'te 0,654, ARM64'te 0,681.
  Çıkarılan kısım simülatörün kendi maliyetidir; kartta onun yerine `SpidevTransport` (ctypes tamponları, `ioctl`
  çağrıları) ve çekirdek süresi vardır. v2'nin kartta azalttığı işin bir kısmı (yeniden kullanılan ctypes tamponları,
  daha az `ioctl`) bu kısımdadır; iki oran da kartı öngörmez.
- Boşaltma başına `ioctl` 4'ten 2'ye indi (1125 Hz, 8 çerçevelik boşaltma: saniyede ~562 → ~281). Sıcaklık okuması
  her boşaltmadan saniyede bire indi.
- Bu sayılar kartın CPU'sunu, spidev sürücüsünün `ioctl` başına sistem süresini ve SPI saatinin etkisini
  göstermez. ADR-0023 kart koşusunda CPU'nun %19,8 puanı sistem süresiydi; v2'nin oradaki etkisi yalnızca kart
  denetimiyle ölçülebilir.

## Kart betiğinin kuru çalıştırması (ARM64 konteyner, 2026-12-15)

`TINY_AERO_BOARD_OUT=/out bash scripts/board_chain_v2_check.sh --dry-run` (simüle IMU, CPU arka ucu, kısa süreler).
Tüm adımlar "tamam": ortam, 6 ayarlı ön koşu + seçim, `dlpf` dinlenme, `ardupilot-1125` v2 dinlenme, öğren + öz-test
(iki kare dalga diliminde de cihaz anomalisi algılandı; dinlenmede yanlış bölüm 0; `rehearsal_summary.py` çıkış 0),
karar. Karar beklendiği gibi `"quick": true, "pass": false, "is_board_measurement": false`; ADR-0027 ek
denetimleri (v2 ve seçilen ayarlar `sensor_stats`'ta) doğru. Süre 3 dk (kısa kip). Simülatörde SPI saati yoktur;
ön koşu CPU'ları ve seçilen ayar (1 MHz, 8 çerçeve) kart için bir şey söylemez.

## Kart oturumu (yapılmadı; kart şu an erişilebilir değil)

```
cd <fork>/takimlar/0rce
sudo bash scripts/remote_session.sh --setup        # her randevuda önce
sudo bash scripts/board_chain_v2_check.sh          # kart masada HAREKETSİZ; ~29 dk, en çok 45 dk
# çıktı: benchmarks/o1_<tarih>/zincir_v2/ + .tar.gz paketi
```

Süre tahmini: ön koşu 6 × (40 s + açılış) ≈ 5 dk; `dlpf` ve aday dinlenmeleri 2 × (600 s + TIDL açılışı) ≈ 21 dk;
öğren + öz-test ≈ 3 dk.
