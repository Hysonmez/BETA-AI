# T3-GEM-O1 Piksel Yerelleştirme, Çevre Dayanımı ve Sürekli Stres Testi

Kart: **T3 Gemstone O1 Obsidian** · Sağlayıcı: `TIDLExecutionProvider` · Eşik: `0.7096` · Tarih: `2026-12-17 15:24:45`

## 1. Piksel düzeyi yerelleştirme (MVTec AD resmî kusur maskeleri)

- **Genel Piksel AUROC:** **`0.9371`** (479,232 piksel, 89 resmî kusur maskesi)
- **Eşikte (`0.710`) piksel Dice / IoU:** `0.5713` / `0.3998`

| Kusur türü | Piksel AUROC |
|---|---:|
| `delik` | **0.9505** |
| `iplik` | **0.9037** |
| `kesik` | **0.9155** |
| `metal_kirlenme` | **0.9864** |
| `renk` | **0.9526** |

## 2. Endüstriyel çevre koşulları dayanım testi (117 görüntü × 6 koşul)

| Koşul | AUROC | AP | F1 | Precision | Recall | Yanlış Alarm |
|---|---:|---:|---:|---:|---:|---:|
| Orijinal (referans) | **0.9926** | 0.9973 | 0.959 | 1.000 | 0.921 | %0.0 |
| Düşük ışık (parlaklık ×0,80) | **0.9960** | 0.9984 | 0.983 | 1.000 | 0.966 | %0.0 |
| Yüksek ışık (parlaklık ×1,20) | **0.9693** | 0.9894 | 0.949 | 0.955 | 0.944 | %14.3 |
| Düşük kontrast (×0,80) | **0.9874** | 0.9961 | 0.947 | 1.000 | 0.899 | %0.0 |
| Odak kayması (3×3 bulanıklık) | **0.9837** | 0.9945 | 0.956 | 0.935 | 0.978 | %21.4 |
| Sensör gürültüsü (σ=5/255) | **0.9944** | 0.9981 | 0.959 | 1.000 | 0.921 | %0.0 |

## 3. Sürekli çalışma stres testi (2000 ardışık kare · 151.0 sn)

- **Ortalama hız:** **13.24 FPS** · **Model gecikmesi ort / p95 / p99 / en kötü:** `71.28 / 71.44 / 71.54 / 74.26 ms`
- **Bellek kararlılığı (RSS):** `365.0 MB → 365.3 MB` (değişim: `+0.25 MB` — sızıntı yok)
- **Termal kararlılık (SoC):** `45.4 °C → 46.1 °C`

| Kare | FPS | Model ort (ms) | Model p99 (ms) | RAM RSS (MB) | SoC (°C) |
|---:|---:|---:|---:|---:|---:|
| 200 | 13.25 | 71.27 | 71.50 | 365.0 | 46.3 |
| 400 | 13.26 | 71.25 | 71.44 | 365.0 | 47.2 |
| 600 | 13.26 | 71.25 | 71.43 | 365.0 | 47.2 |
| 800 | 13.25 | 71.29 | 71.56 | 365.0 | 46.3 |
| 1000 | 13.25 | 71.27 | 71.51 | 365.0 | 46.6 |
| 1200 | 13.24 | 71.34 | 71.85 | 365.2 | 46.8 |
| 1400 | 13.25 | 71.29 | 71.48 | 365.2 | 46.6 |
| 1600 | 13.25 | 71.28 | 71.47 | 365.2 | 46.6 |
| 1800 | 13.25 | 71.28 | 71.50 | 365.3 | 45.9 |
| 2000 | 13.25 | 71.27 | 71.56 | 365.3 | 46.1 |
