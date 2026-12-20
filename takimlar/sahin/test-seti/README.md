# test-seti/

Görsel konum kestirimi (regresyon) test verisi: **300 kamera karesi** (`ornekler/`) ve `etiketler.csv`.

- **Harita (kartta saklanan):** SWISSIMAGE ortofotosu, **2021** yılı, 2×2 km (sol üst köşe LV95 E 2 595 000, N 1 198 000; Bern'in batısı), 0,5 m/piksel.
- **Kareler:** aynı bölgenin **başka yıllara ait** ortofotolarından (`y2018_*`: 2018 yazı, `y2024_*`: 2024 baharı, yapraksız) kesilmiş
  640×480 görüntüler. Her kare rastgele konum, yön (0–360°) ve yer izinde (300–500 m genişlik, ≈ 215–360 m irtifa) üretildi;
  köşelere %2 rastgele kayma (hafif eğiklik), gürültü ve JPEG (kalite 85) eklendi. Yıllar farklı olduğu için mevsim, bitki örtüsü,
  yapılaşma ve gölge farkları gerçektir; harita yılının (2021) hiçbir görüntüsü test karesi değildir.
- **Eğitim verisiyle ilişkisi:** XFeat'in hazır ağırlıkları, bu bölgeden 6–77 km uzaktaki 8 ayrı bölgenin ortofotolarıyla ince ayarlandı; test bölgesinin hiçbir görüntüsü eğitimde kullanılmadı (örtüşme %0). Hızlandırıcı derlemesinin 8 bit
  kalibrasyonu yalnız 2021 harita yılından 16 kareyle yapıldı; test yılları (2018, 2024) kalibrasyonda kullanılmadı.

## etiketler.csv

| Sütun | Anlamı | Programa girer mi? |
|---|---|---|
| `dosya_adi` | `ornekler/` içindeki dosya | evet |
| `x_m`, `y_m` | **Gerçek** kare merkezi; haritanın sol üst köşesinden metre (x doğu, y güney) | **hayır**, yalnız puanlamada (`src/puanla.py`) |
| `yon_tahmin_derece` | Pusula (IMU) yönü; gerçek yönden ±10° hatalı | evet |
| `yer_izi_tahmin_m` | Barometre irtifasından hesaplanan kare genişliği; gerçekten ±%10 hatalı | evet |
| `onceki_x_m`, `onceki_y_m` | Önceki konum tahmini; gerçek merkezden en çok 75 m uzakta | evet |

İpuçları bilerek hatalıdır: gerçek uçuşta da pusula, barometre ve önceki konum kusurludur. `src/konum.py` bu dosyadan yalnız
ipucu sütunlarını okur (`IPUCU_SUTUNLARI`); cevap sütunlarına yalnız `src/puanla.py` bakar.

Kareleri üreten betik: `training/sinav_uret.py` (tohum 1). © swisstopo (SWISSIMAGE, açık veri).
