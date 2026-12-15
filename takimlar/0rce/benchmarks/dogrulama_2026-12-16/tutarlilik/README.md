# ADR-0030 sonuçları: dinlenmede sensörler arası tutarlılık

Ön kayıt ve yorum: [`docs/adr/0030-rest-cross-sensor-consistency.md`](../../../docs/adr/0030-rest-cross-sensor-consistency.md)
(ön kayıt commit'i `fae907c`). Test bölmesi (NO_FAULT5/6, FAULT_M4_*, `test.npz`) ve `test-seti/` hiç okunmadı.
Kart dışında üretildi; kartta yeni ölçüm yok (B1 ve B2, kartta daha önce kaydedilmiş dosyalar).

**Sonuç: olumsuz** (ön kayıtlı kurala göre). Yanlış bayrak yok (K1 geçti), değerlendirilen 40 enjeksiyonun
40'ı 3 dinlenme penceresi içinde tespit edildi; ama kapsama koşulu (her tür V1'in **üç** IMU'sunda) sağlanmadı:
`NO_FAULT4` IMU 1'de dağıtılmış dinlenme kapısı **hiçbir** pencereyi dinlenme saymıyor (yerdeyken ivme AC RMS
≈ 0,08–0,09 m/s² > kapı 0,060; sonradan yapılan tanı, `tani_imu_acrms.json`), bu yüzden IMU 1'de ne yanlış bayrak ne de tespit ölçülebildi. İzleyici varsayılan
olarak kapalı kalır.

| Dosya | İçerik |
|---|---|
| `karar.json` | K1/K2 ve bilgi denetimleri, sonuç |
| `kart_dinlenme.json` | B1 (`o1_2026-12-11/kayit/dinlenme_01.csv`, ham, 60 s) özeti; B2 vekili (5 kart JSONL günlüğü); bu Mac'te pencere başına CPU maliyeti |
| `dogrulama_temiz.json` | V1 `NO_FAULT4` ve V2 `FAULT_M3_5/_10`, IMU 0/1/2, kaydın tamamı: dinlenme pencereleri, taban anı, bayrak açılışları, norm/eğim/artık en büyükleri, sıcaklık aralığı, (c) etiketi |
| `enjeksiyon.json` | 40 enjeksiyon denemesi (V1, IMU 0 ve 2, iki dinlenme aralığı × 10 tür): tespit penceresi, diğer bayraklar, jiroskop basamaklarında aralık sonu (c) etiketi |
| `arm64_maliyet.json` | Pencere başına maliyet, ARM64 kapsayıcısı (Neoverse-N1, numpy 1.21, `--network none`); **arşivlenmemiş komutla** üretildi (aşağıya bakın) |
| `arm64_maliyet_yeniden.json` | Aynı ölçümün arşivli betikle (`training/consistency_diag.py cost`) ARM64 kapsayıcısında yeniden koşusu |
| `tani_imu_acrms.json` | Tanı (karara girmez, sonuçlardan sonra): `NO_FAULT4` ilk sürekli parçanın ilk 20 s'si (yerde), IMU başına geçerli pencerelerin ivme/jiroskop AC RMS dağılımı ve kapıyı aşan pencere sayısı |
| `arm64_kuru_calistirma/` | `scripts/board_consistency_check.sh --dry-run` çıktısı ARM64 kapsayıcısında (inceleme düzeltmelerinden sonraki betikle yeniden koşuldu): **SİMÜLASYON VERİSİ** (simüle ICM-20948), kart sonucu değildir |

## Sayılar

- **B1 kart ham dinlenme** (700 pencere, hepsi dinlenme): 0 bayrak. Norm 0,9883–0,9916 g (ortanca 0,9897 g),
  tabana göre en büyük sapma %0,20, en büyük eğim 0,074°, jiroskop artığı en çok 0,053 °/s, takılı kanal yok.
  Sıcaklık sütunu yok → (c) `kararli` (bias değişimi 0,005 °/s).
- **B2 kart JSONL vekili** (bilgi): 5 günlükte 0 vekil açılış; bias EWMA'sının tabana göre en büyük değişimi
  0,054–0,129 °/s (eşik 0,5).
- **V1 `NO_FAULT4`**: IMU 0 ve IMU 2'de 211'er dinlenme penceresi, 0 bayrak; norm 0,9960–0,9993 g (IMU 0) ve
  1,0010–1,0024 g (IMU 2), en büyük eğim 0,09° / 0,08°, jiroskop artığı en çok 0,19 / 0,16 °/s. IMU 1: 0 dinlenme
  penceresi.
- **V2 `FAULT_M3_*`** (bilgi): IMU 0/2'de 0 bayrak; IMU 1'de yine 0 dinlenme penceresi.
- **Enjeksiyon** (V1, IMU 0 ve IMU 2, enjeksiyon anları 63,6 s ve 150,5 s): ölçek +%5 4/4, jiroskop +1 °/s
  basamağı 12/12, takılı kanal 24/24; değerlendirilemeyen deneme yok. Tespit: jiroskop 1. pencerede, ölçek ve takılı
  kanal 2. pencerede (kalıcılık 2). Hiçbir denemede beklenmeyen başka bayrak açılmadı. (c): 12 jiroskop basamağının
  hepsinde aralık sonunda `aciklanamayan` (sıcaklık aralığı < 1 °C iken bias değişti).
- **CPU maliyeti** (`update`, dinlenme penceresi başına): bu Mac ortalama 84 µs (ortanca 30, p99 391 µs);
  ARM64 kapsayıcısı ortalama 75 µs (ortanca 71, p95 90, p99 139 µs; arşivlenmemiş komut), arşivli betikle yeniden
  koşu ortalama 74 µs (ortanca 70, p95 86, p99 129 µs, n = 2100). Pencere aralığı 85,3 ms olduğundan ≈ %0,1 tek
  çekirdek. Kartta ölçülmedi.
- **IMU 1 tanısı** (`tani_imu_acrms.json`, karara girmez): `NO_FAULT4` ilk parçanın ilk 20 s'sinde (172 geçerli
  pencere) ivme AC RMS ortancası IMU 0 0,0148, IMU 1 0,0917, IMU 2 0,0147 m/s² (IMU 1 en düşük 0,0734, p10
  0,0816); kapı 0,0604. IMU 1'de 172 pencerenin 172'si kapının üstünde (0 dinlenme), IMU 0 ve 2'de 162'şer dinlenme.

## Üretim

```
python -m training.consistency_eval --out benchmarks/dogrulama_2026-12-16/tutarlilik   # ~7 s
```

Tanı ve arşivli maliyet ölçümü:

```
python -m training.consistency_diag acrms --out benchmarks/dogrulama_2026-12-16/tutarlilik/tani_imu_acrms.json
# ARM64 kapsayıcısında (takım klasörünün src/, training/, model/manifest.json ve B1 CSV'si kopyalanarak):
docker run --rm --network none --cpus=1.5 -v <kopya>:/w -w /w tiny-aero-arm64:ubuntu2204 \
    python3 -m training.consistency_diag cost --repeat 3 --label "..." --out /w/arm64_maliyet_yeniden.json
```

`arm64_maliyet.json` ilk ölçümdür; onu üreten komut ya da betik arşivlenmedi (açıklamasındaki "board CSV windows
x3" ölçümünü üreten kod repoda yoktu). Bu yüzden aynı ölçüm, yukarıdaki arşivli betikle yeniden koşuldu (`arm64_maliyet_yeniden.json`); iki
sonuç birbirine yakındır, zamanlama ölçümü olduğundan birebir aynı değildir.

ARM64 kuru çalıştırma: takım klasörünün `src/`, `scripts/`, `model/` alt klasörleri ARM64 sunucusuna kopyalandı,
`tiny-aero-arm64:ubuntu2204` kapsayıcısında `--network none` ile
`TINY_AERO_BOARD_OUT=<geçici> bash scripts/board_consistency_check.sh --dry-run` çalıştırıldı, çıktı alındı, sonra
sunucudaki geçici klasör silindi.

**Gizlilik notu.** Sunucu çekirdek sürüm dizesi sunucu sağlayıcısının adını içerdiği için repoda iki yerde
`[sunucu çekirdek adı repoda gizlendi]` ile değiştirildi: `arm64_kuru_calistirma/ortam.txt` (`kernel:` satırı) ve
`arm64_kuru_calistirma/rest_tutarlilik.jsonl.gz` (`identity` kaydının `kernel` alanı; dosya yeniden sıkıştırıldı,
diğer satırlar aynı). Başka dosyada değişiklik yok. Bu klasördeki tüm metin dosyaları ve açılmış `.gz` dosyaları
sağlayıcı adı için tarandı; eşleşme yok.
