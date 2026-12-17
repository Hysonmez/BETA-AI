# Gerçek T3-GEM-O1 (TIDL INT8) Kusur Türü ve Hata Analizi

Bu rapor, `T3 Gemstone O1 Obsidian` (`TIDLExecutionProvider`, INT8, 22/22 düğüm C7x+MMA, **13,25 FPS**) üzerinde `olcum/calistir.py` ile üretilen 117 gerçek MVTec AD `carpet` test görüntüsü çıktısından (`docs/kart_skorlari_int8.csv`) `training/analiz_grafik.py` ile otomatik oluşturulmuştur.

![T3-GEM-O1 Donanım ve Kusur Analizi](grafikler.svg)

- **Genel Görüntü AUROC:** `0.9926` · **Ortalama Kesinlik (AP):** `0.9973`
- **Karar eşiği (sızıntısız doğrulama eşiği):** `0.7096` · **Sağlam yanlış alarm:** `0 / 28` (**%0,0**)

## Kusur türü bazında başarım (gerçek INT8 kart çıktısı)

| Kategori | Örnek | AUROC (sağlama karşı) | Eşikte yakalama (Recall) | Medyan skor | Min – Maks skor |
|---|---:|---:|---:|---:|---:|
| **Sağlam** *(negatif)* | 28 | — | Yanlış alarm: **0/28 (%0)** | 0.063 | -0.111 – 0.499 |
| **Renk lekesi** | 19 | **0.9727** | 14/19 (**%73.7**) | 1.196 | 0.150 – 10.786 |
| **Kesik** | 17 | **1.0000** | 17/17 (**%100.0**) | 3.463 | 1.371 – 7.996 |
| **Delik** | 17 | **1.0000** | 17/17 (**%100.0**) | 3.289 | 0.848 – 10.786 |
| **Metal kirlenme** | 17 | **1.0000** | 17/17 (**%100.0**) | 3.027 | 0.848 – 5.381 |
| **İplik** | 19 | **0.9925** | 17/19 (**%89.5**) | 3.027 | 0.412 – 9.478 |

## Hata analizi: eşik altında kalan 7 kusur örneği

Şeffaflık amacıyla, karar eşiği (`0,710`) altında kalan tüm kusur görüntüleri aşağıda listelenmiştir:

| Dosya | Kusur türü | INT8 skor | Eşik (`0,710`) farkı |
|---|---|---:|---:|
| `hali_0105.jpg` | Renk lekesi | 0.1502 | -0.5594 |
| `hali_0061.jpg` | İplik | 0.4118 | -0.2978 |
| `hali_0101.jpg` | Renk lekesi | 0.4990 | -0.2107 |
| `hali_0104.jpg` | Renk lekesi | 0.4990 | -0.2107 |
| `hali_0064.jpg` | İplik | 0.5861 | -0.1235 |
| `hali_0110.jpg` | Renk lekesi | 0.5861 | -0.1235 |
| `hali_0102.jpg` | Renk lekesi | 0.6733 | -0.0363 |

**Gözlem (gerçek INT8 hata analizi):** Yapısal doku bozulmalarında (**Kesik 17/17, Delik 17/17, Metal kirlenme 17/17**) T3-GEM-O1 INT8 modeli **%100 yakalama ve `1,0000` AUROC** elde etmiştir. Eşik (`0.710`) altında kalan 7 örneğin 5'i düşük kontrastlı **Renk lekesi** (AUROC `0,9727`), 2'si ise 256×256 çözünürlükte incelen **İplik** kusurudur (AUROC `0,9925`). Tüm kusur türlerinde AUROC `≥ 0,973` düzeyindedir; bu da INT8 sıralama gücünün korunduğunu, yalnızca `%0 yanlış alarm` hedefleyen muhafazakâr eşik nedeniyle düşük kontrastlı sınır vakaların reddedildiğini gösterir.
