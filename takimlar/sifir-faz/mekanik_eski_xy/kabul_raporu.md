# Kabul kontrolleri raporu

`python araclar/uret.py` tarafından üretilir; elle düzenlemeyin.

| Kontrol | Sonuç |
|---|---|
| STL'ler baskı alanına sığıyor | ✅ |
| 64 hücrede çakışma yok | ✅ |
| Vuruş/sensör noktası | ✅ |
| Yukarı konumda ≥ 6 mm | ✅ |
| Plaka ≥ 8 mm | ✅ |
| Mil boşluğu ≥ 10 mm | ✅ |
| Sabitler params.scad'da | ✅ |

## 1. Her STL 220 × 220 × 200 mm içine sığıyor mu

| STL | Adet | X | Y | Z | Sığıyor | Desteksiz? (aşağı bakan yüz, mm²: toplam / yatay köprü) |
|---|---|---|---|---|---|---|
| `p1_uc_blogu_on_sol.stl` | 1 | 50.0 | 30.0 | 125.0 | ✅ | 108 / 8 |
| `p1_uc_blogu_on_sag.stl` | 1 | 53.0 | 30.0 | 125.0 | ✅ | 108 / 8 |
| `p1_uc_blogu_arka_sol.stl` | 1 | 50.0 | 30.0 | 125.0 | ✅ | 59 / 8 |
| `p1_uc_blogu_arka_sag.stl` | 1 | 53.0 | 30.0 | 125.0 | ✅ | 59 / 8 |
| `p2_kose_destegi.stl` | 4 | 34.5 | 34.5 | 25.5 | ✅ | 0 / 0 |
| `p3_y_kizagi_sag.stl` | 1 | 51.0 | 58.5 | 92.0 | ✅ | 658 / 125 |
| `p3_y_kizagi_sol.stl` | 1 | 38.0 | 58.5 | 92.0 | ✅ | 673 / 125 |
| `p4_kafa_tasiyici.stl` | 1 | 26.0 | 71.0 | 60.0 | ✅ | 424 / 268 |
| `p5_takim_plakasi.stl` | 1 | 82.0 | 69.6 | 90.5 | ✅ | 207 / 179 |
| `hammer_arm_t12.stl` | 1 | 61.0 | 20.0 | 8.0 | ✅ | 7 / 0 |
| `hammer_arm_t16.stl` | 1 | 61.0 | 20.0 | 8.0 | ✅ | 7 / 0 |
| `hammer_arm_t20.stl` | 1 | 61.0 | 20.0 | 8.0 | ✅ | 7 / 0 |
| `p7_sensor_kizagi.stl` | 1 | 42.4 | 37.6 | 29.6 | ✅ | 13 / 13 |
| `p8_x_cetvel_a.stl` | 1 | 202.5 | 12.0 | 15.8 | ✅ | 0 / 0 |
| `p8_x_cetvel_b.stl` | 1 | 202.5 | 12.0 | 15.8 | ✅ | 110 / 110 |
| `p8_y_cetvel_a.stl` | 1 | 212.5 | 12.8 | 15.0 | ✅ | 17 / 7 |
| `p8_y_cetvel_b.stl` | 1 | 212.5 | 12.8 | 15.0 | ✅ | 135 / 120 |
| `p8_sg90_kam.stl` | 1 | 15.6 | 25.0 | 4.0 | ✅ | 0 / 0 |
| `p8_sg90_kam_ayna.stl` | 0 | 15.6 | 25.0 | 4.0 | ✅ | 0 / 0 |
| `detent_t12.stl` | 2 | 45.0 | 11.0 | 8.0 | ✅ | 33 / 0 |
| `detent_t16.stl` | 2 | 45.0 | 11.0 | 8.0 | ✅ | 33 / 0 |
| `detent_t20.stl` | 2 | 45.0 | 11.0 | 8.0 | ✅ | 33 / 0 |
| `p10_temas_basligi_x6.stl` | 1 | 66.0 | 6.0 | 4.0 | ✅ | 0 / 0 |
| `p11_kablo_kelepcesi_x2.stl` | 1 | 30.0 | 30.0 | 8.0 | ✅ | 89 / 89 |
| `p11_arduino_tablasi.stl` | 1 | 110.0 | 70.0 | 11.0 | ✅ | 0 / 0 |

Aşağı bakan yüzlerin neredeyse tamamı yatay köprüdür (delik tavanları, kanal üstleri; en geniş açıklık ≈ 14 mm). 45°'den dik serbest çıkıntı yoktur; ayrıntı README'de.

## 2. 64 hücrenin her birinde çakışma

Kafa 64 hücrenin her birine götürüldü; iki durumda denendi: **hareket** (sensör yukarıda, kol dinlenmede) ve **çalışma** (sensör panelde, bilye vuruş anında). Baskı parçaları birbirleriyle, satın alınan parça maketleriyle (servolar, miller, kart, bilye) ve panelle karşılaştırıldı. 0.5 mm³ altı kesişim yüzey teması sayıldı.

✅ İzin verilmeyen çakışma yok (A1, A8, H1, H8 köşeleri dahil).

Bilerek bırakılan temaslar: `p6` × `ball` (bilye sıkı geçme); `xdet` × `xr` (tırnak ön yükü); `ydet` × `yr` (tırnak ön yükü)

## 3. Vuruş noktası hücre merkezinde, sensör panelin içinde

✅ Vuruş anında bilyenin alt noktası kafa orijininden (x, y, z) = (+0.000, +0.000, +0.035) mm uzakta; kafa her hücrede tam hücre merkezine oturur (cetvel çentikleri = hücre merkezi + 35 mm, tırnak burnu kafa merkezi + 35 mm). Sensör temas noktası vuruş noktasından +Y 20.0 mm; en uç satırda |Y| = 142.5 < 150.

## 4. SG90 yukarıdayken sensör ucu ve bilye ≥ 6 mm

✅ Sensör ucu panelden 12.00 mm, bilye (dinlenme açısında) 45.03 mm yukarıda.

## 5. Takım plakası panelden ≥ 8 mm

✅ P5'in en alt noktası panel üst yüzünden 8.00 mm yukarıda. (Bilye ve temas başlığı dışındaki bütün kafa parçalarının en alt noktası: 8.00 mm; sensör kızağı aşağı konumda 2.40 mm.)

## 6. X milleri ile Y milleri arasında ≥ 10 mm dikey boşluk

✅ X milinin altı ile Y milinin üstü arasında 17.15 mm.

## 7. Bütün sabit sayılar params.scad'da

✅ params.scad dışındaki .scad dosyalarında sayı sabiti yok (yalnızca 0, 1, 2 ve 90/180/360 dik açıları kullanılıyor).

[ÖLÇ] işaretli, parça gelince ölçülecek 29 değer:

- `// [ÖLÇ] işaretli değerler satın alınan parça gelince kumpasla ölçülüp güncellenmelidir.`
- `panel_t        = 4;        // [ÖLÇ] kompozit panelin gerçek kalınlığı`
- `lm_d           = 15;       // [ÖLÇ] 14.9–15.1 arası değişir`
- `sg_l           = 22.8;     // [ÖLÇ] gövde boyu`
- `sg_w           = 12.2;     // [ÖLÇ] gövde eni`
- `sg_h           = 22.7;     // [ÖLÇ] gövde yüksekliği (alt yüz -> gövde üst yüzü)`
- `sg_ear_span    = 32.2;     // [ÖLÇ] kulak uçtan uca`
- `sg_ear_hole    = 27.8;     // [ÖLÇ] kulak delik aralığı`
- `sg_ear_z       = 15.9;     // [ÖLÇ] kulak alt yüzü, gövde altından`
- `sg_ear_t       = 2.5;      // [ÖLÇ] kulak kalınlığı`
- `sg_shaft_off   = 5.9;      // [ÖLÇ] mil merkezi – gövde ucu`
- `sg_top_h       = 4.0;      // [ÖLÇ] gövde üstünden spline ucuna`
- `horn_t         = 2.0;      // [ÖLÇ] horn plaka kalınlığı`
- `horn_r         = 10;       // [ÖLÇ] horn yarıçapı (çakışma maketi)`
- `horn_hub_d     = 7;        // [ÖLÇ] horn göbeği`
- `horn_hole_r1   = 9.5;      // [ÖLÇ] horn delik yarıçapı 1`
- `horn_hole_r2   = 13.5;     // [ÖLÇ] horn delik yarıçapı 2`
- `sensor_board   = [30, 22]; // [ÖLÇ] kart (X uzun kenar, Y kısa kenar)`
- `sensor_board_t = 1.6;      // [ÖLÇ]`
- `sensor_hole_d  = 3;        // [ÖLÇ] montaj deliği çapı`
- `sensor_hole_spacing = 15;  // [ÖLÇ] iki delik aralığı (X yönünde)`
- `sensor_hole_dy = 0;        // [ÖLÇ] deliklerin kart merkezine göre Y kaçıklığı`
- `sensor_disk_d  = 20;       // [ÖLÇ] piezo disk çapı`
- `sensor_disk_t  = 0.6;      // [ÖLÇ] piezo disk kalınlığı`
- `sensor_disk_off= [0, 0];   // [ÖLÇ] disk merkezinin kart merkezine göre konumu`
- `sensor_conn_side = -1;     // [ÖLÇ] konnektör kartın -X (−1) / +X (+1) ucunda`
- `sensor_comp_h  = 4;        // [ÖLÇ] kart üstündeki bileşen yüksekliği (cep derinliği payı)`
- `spring_d       = 4.5;      // [ÖLÇ]`
- `spring_free    = 20;       // [ÖLÇ] serbest boy`

## Hesaplanan değerler

```
strike_stop_deg=26.3878 spring_up_len=7 cap_z=45 yr_z=[73, 88] xr_z=[131, 146] p4_z=[98.49, 123.51] lift_shaft=[54.4, 35.1, 19]
```
