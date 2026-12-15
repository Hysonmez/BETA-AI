# ADR-0030 sonuçları: dinlenmede sensörler arası tutarlılık

Ön kayıt ve yorum: [`docs/adr/0030-rest-cross-sensor-consistency.md`](../../../docs/adr/0030-rest-cross-sensor-consistency.md)
(ön kayıt commit'i `fae907c`). Test bölmesi (NO_FAULT5/6, FAULT_M4_*, `test.npz`) ve `test-seti/` hiç okunmadı.
Kart dışında üretildi; kartta yeni ölçüm yok (B1 ve B2, kartta daha önce kaydedilmiş dosyalar).

**Sonuç: olumsuz** (ön kayıtlı kurala göre). Yanlış bayrak yok (K1 geçti), değerlendirilen 40 enjeksiyonun
40'ı 3 dinlenme penceresi içinde tespit edildi; ama kapsama koşulu (her tür V1'in **üç** IMU'sunda) sağlanmadı:
`NO_FAULT4` IMU 1'de dağıtılmış dinlenme kapısı **hiçbir** pencereyi dinlenme saymıyor (yerdeyken ivme AC RMS
≈ 0,08–0,09 m/s² > kapı 0,060), bu yüzden IMU 1'de ne yanlış bayrak ne de tespit ölçülebildi. İzleyici varsayılan
olarak kapalı kalır.

| Dosya | İçerik |
|---|---|
| `karar.json` | K1/K2 ve bilgi denetimleri, sonuç |
| `kart_dinlenme.json` | B1 (`o1_2026-12-11/kayit/dinlenme_01.csv`, ham, 60 s) özeti; B2 vekili (5 kart JSONL günlüğü); bu Mac'te pencere başına CPU maliyeti |
| `dogrulama_temiz.json` | V1 `NO_FAULT4` ve V2 `FAULT_M3_5/_10`, IMU 0/1/2, kaydın tamamı: dinlenme pencereleri, taban anı, bayrak açılışları, norm/eğim/artık en büyükleri, sıcaklık aralığı, (c) etiketi |
| `enjeksiyon.json` | 40 enjeksiyon denemesi (V1, IMU 0 ve 2, iki dinlenme aralığı × 10 tür): tespit penceresi, diğer bayraklar, jiroskop basamaklarında aralık sonu (c) etiketi |
| `arm64_maliyet.json` | Pencere başına maliyet, ARM64 kapsayıcısı (Neoverse-N1, numpy 1.21, `--network none`) |
| `arm64_kuru_calistirma/` | `scripts/board_consistency_check.sh --dry-run` çıktısı ARM64 kapsayıcısında: **SİMÜLASYON VERİSİ** (simüle ICM-20948), kart sonucu değildir |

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
  ARM64 kapsayıcısı ortalama 75 µs (ortanca 71, p95 90, p99 139 µs). Pencere aralığı 85,3 ms olduğundan
  ≈ %0,1 tek çekirdek. Kartta ölçülmedi.

## Üretim

```
python -m training.consistency_eval --out benchmarks/dogrulama_2026-12-16/tutarlilik   # ~7 s
```

ARM64 maliyeti ve kuru çalıştırma: takım klasörü ARM64 sunucusuna kopyalandı, `tiny-aero-arm64:ubuntu2204`
kapsayıcısında `--network none` ile çalıştırıldı, sonra sunucudaki geçici klasör silindi. `arm64_kuru_calistirma/ortam.txt` içindeki çekirdek sürüm dizesi (sunucu sağlayıcısını gösterdiği için) repoda gizlendi; başka değişiklik yok.
