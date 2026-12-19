# Kabul kontrolleri raporu

`python araclar/uret.py` ile üretilir.

| Kontrol | Sonuç |
|---|---|
| STL'ler 220 × 220 × 200'e sığıyor | ✅ |
| Çakışma yok | ✅ |
| Vuruş noktası, ayaklar her hücrede panelde | ✅ |
| Dinlenmede bilye ≥ 6 mm, plaka panele değmiyor | ✅ |
| Kafa dengede, temas ucu yüklü | ✅ |
| Sabitler params.scad'da | ✅ |

## 1. Baskı parçaları ve filament

| STL | Adet | X × Y × Z (mm) | Dolu hacim (cm³) | Tahmini filament (g) |
|---|---|---|---|---|
| `kafa.stl` | 1 | 72 × 61 × 43 | 14.5 | 9.9 |
| `vurucu_kol_t12.stl` | 1 | 48 × 16 × 8 | 2.3 | 1.6 |
| `vurucu_kol_t16.stl` | 1 | 48 × 16 × 8 | 2.4 | 1.6 |
| `vurucu_kol_t20.stl` | 1 | 48 × 16 × 8 | 2.4 | 1.6 |
| `temas_basligi_x6.stl` | 1 | 66 × 6 × 5 | 0.4 | 0.3 |

Kafa + bir kol + başlıklar: **≈ 12 g PLA** (3 duvar, %25 dolulukla kabaca; dolu hacmin %55'i). Üç kol sürümünü birden basarsanız birkaç gram eklenir.

## 2. Çakışma (kafa parçaları, servo, kart, bilye, panel)

✅ Çakışma yok (vuruş anında ve dinlenmede).
Bilerek bırakılan: bilye sıkı geçme.

## 3. Vuruş noktası ve kenar hücreler

✅ Vuruş anında bilyenin alt noktası kafa orijininde (+0.000, +0.000, +0.035) mm. Temas ucu +Y 20.0 mm'de panele değiyor. Kafa en kenar hücrede (merkez ±75) dururken iki ayak ve temas ucu panelin içinde kalıyor (panel ±100).

## 4. Yükseklikler

✅ Dinlenmede bilye panelden 34.0 mm yukarıda. Plakanın altı panelden 3.0 mm yukarıda (yalnızca ayaklar, temas ucu ve bilye panele değer).

## 5. Denge ve temas ucundaki yük

✅ Toplam ≈ 40 g (2 M8 somun dahil), ağırlık merkezi (x, y) = (+2.7, -1.4) mm. Yük dağılımı: sol ayak 8.0 g, sağ ayak 13.7 g, **temas ucu 17.9 g** (≈ 0.18 N). Üç yük de pozitif: kafa devrilmez. Somun sayısı `nut_count` ile değişir; uçtaki yük ağırlık merkezine göre değişir.

## 6. Bütün sabit sayılar params.scad'da

✅ Diğer .scad dosyalarında sayı sabiti yok (0, 1, 2 ve dik açılar hariç).

[ÖLÇ] işaretli, parça gelince ölçülecek 26 değer:

- `// Diğer .scad dosyalarında sabit sayı yoktur. [ÖLÇ] = parça gelince kumpasla ölçüp güncelle.`
- `panel_t        = 4;        // [ÖLÇ]`
- `ped_t          = 3;        // [ÖLÇ]`
- `sg_l           = 22.8;     // [ÖLÇ] gövde boyu`
- `sg_w           = 12.2;     // [ÖLÇ] gövde eni`
- `sg_h           = 22.7;     // [ÖLÇ] gövde yüksekliği`
- `sg_ear_span    = 32.2;     // [ÖLÇ] kulak uçtan uca`
- `sg_ear_hole    = 27.8;     // [ÖLÇ] kulak delik aralığı`
- `sg_ear_z       = 15.9;     // [ÖLÇ] kulak alt yüzü, gövde altından`
- `sg_ear_t       = 2.5;      // [ÖLÇ]`
- `sg_shaft_off   = 5.9;      // [ÖLÇ] mil merkezi – gövde ucu`
- `sg_top_h       = 4.0;      // [ÖLÇ] gövde üstünden spline ucuna`
- `horn_t         = 2.0;      // [ÖLÇ]`
- `horn_r         = 10;       // [ÖLÇ] (çakışma maketi)`
- `horn_hole_r1   = 9.5;      // [ÖLÇ]`
- `horn_hole_r2   = 13.5;     // [ÖLÇ]`
- `sensor_board   = [30, 22]; // [ÖLÇ] (X, Y)`
- `sensor_board_t = 1.6;      // [ÖLÇ]`
- `sensor_hole_spacing = 15;  // [ÖLÇ] iki delik aralığı (X)`
- `sensor_hole_dy = 0;        // [ÖLÇ]`
- `sensor_disk_d  = 20;       // [ÖLÇ]`
- `sensor_disk_t  = 0.6;      // [ÖLÇ]`
- `sensor_disk_off= [0, 0];   // [ÖLÇ] disk merkezi, kart merkezine göre`
- `foot_d         = 10;       // [ÖLÇ] yapışkanlı lastik ayak`
- `nut_mass       = 5;        // [ÖLÇ] g, bir M8 somun`
- `board_mass     = 5;        // [ÖLÇ] g`

## Hesaplanan değerler

```
vurus_durma_acisi_deg=25.2438 servo_mili=[29.4449, 22] temas_ucu_boyu=4.9 ayaklar=[[-19, -19], [19, -19]] pim=[[-25.3, 0]]
```
