# T3-GEM-O1 Piksel Yerelleştirme, Çevre Dayanımı ve Sürekli Stres Testi

Kart: **T3 Gemstone O1 Obsidian** · Sağlayıcı: `TIDLExecutionProvider` · Eşik: `0.7096` · Tarih: `2026-12-18 19:34:04`

## 1. Piksel düzeyi yerelleştirme (MVTec AD resmî kusur maskeleri)

- **Genel Piksel AUROC:** **`0.9417`** (479,232 piksel, 89 resmî kusur maskesi)
- **Eşikte (`0.710`) piksel Dice / IoU:** `0.6082` / `0.4370`

| Kusur türü | Piksel AUROC |
|---|---:|
| `delik` | **0.9526** |
| `iplik` | **0.9061** |
| `kesik` | **0.9171** |
| `metal_kirlenme` | **0.9928** |
| `renk` | **0.9712** |

## 2. Endüstriyel çevre koşulları dayanım testi (117 görüntü × 6 koşul)

| Koşul | AUROC | AP | F1 | Precision | Recall | Yanlış Alarm |
|---|---:|---:|---:|---:|---:|---:|
| Orijinal (referans) | **1.0000** | 1.0000 | 0.994 | 1.000 | 0.989 | %0.0 |
| Düşük ışık (parlaklık ×0,80) | **0.9996** | 0.9999 | 0.989 | 1.000 | 0.978 | %0.0 |
| Yüksek ışık (parlaklık ×1,20) | **0.9876** | 0.9961 | 0.967 | 0.946 | 0.989 | %17.9 |
| Düşük kontrast (×0,80) | **0.9972** | 0.9992 | 0.971 | 1.000 | 0.944 | %0.0 |
| Odak kayması (3×3 bulanıklık) | **0.9946** | 0.9984 | 0.951 | 0.917 | 0.989 | %28.6 |
| Sensör gürültüsü (σ=5/255) | **0.9996** | 0.9999 | 0.989 | 1.000 | 0.978 | %0.0 |

## 3. Sürekli çalışma stres testi (2000 ardışık kare · 152.8 sn)

- **Ortalama hız:** **13.09 FPS** · **Model gecikmesi ort / p95 / p99 / en kötü:** `72.02 / 72.18 / 72.3 / 75.62 ms`
- **Bellek kararlılığı (RSS):** `367.0 MB → 367.5 MB` (değişim: `+0.50 MB` — sızıntı yok)
- **Termal kararlılık (SoC):** `47.0 °C → 46.1 °C`

| Kare | FPS | Model ort (ms) | Model p99 (ms) | RAM RSS (MB) | SoC (°C) |
|---:|---:|---:|---:|---:|---:|
| 200 | 13.10 | 72.03 | 72.23 | 367.1 | 47.7 |
| 400 | 13.09 | 72.04 | 72.24 | 367.3 | 47.2 |
| 600 | 13.09 | 72.06 | 72.33 | 367.3 | 47.2 |
| 800 | 13.10 | 72.02 | 72.29 | 367.3 | 47.7 |
| 1000 | 13.10 | 72.01 | 72.23 | 367.3 | 47.7 |
| 1200 | 13.10 | 72.01 | 72.18 | 367.4 | 47.5 |
| 1400 | 13.11 | 72.01 | 72.24 | 367.4 | 47.0 |
| 1600 | 13.10 | 72.00 | 72.22 | 367.5 | 47.0 |
| 1800 | 13.10 | 72.02 | 72.34 | 367.5 | 46.8 |
| 2000 | 13.10 | 72.03 | 72.38 | 367.5 | 46.6 |
