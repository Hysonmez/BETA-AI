# Gerçek T3-GEM-O1 (TIDL INT8 + Paralel A53 CIE-Lab, v3) Kusur Türü ve Hata Analizi

Bu rapor, `T3 Gemstone O1 Obsidian` (`TIDLExecutionProvider`, INT8, 22/22 düğüm C7x+MMA + eşzamanlı ARM Cortex-A53 görüntüye göreli CIE-Lab renk kolu, **13,1 FPS** tek çekirdek / **22,6 FPS** çift C7x) üzerinde üretilen 117 gerçek MVTec AD `carpet` test görüntüsü çıktısından (`docs/kart_skorlari_int8.csv`) `training/analiz_grafik.py` ile otomatik oluşturulmuştur.

![T3-GEM-O1 Donanım ve Kusur Analizi](grafikler.svg)

- **Genel Görüntü AUROC:** `1.0000` · **Ortalama Kesinlik (AP):** `1.0000`
- **Karar eşiği (sızıntısız doğrulama eşiği):** `0.7096` · **Sağlam yanlış alarm:** `0 / 28` (**%0,0**)

## Kusur türü bazında başarım (gerçek INT8 + A53 CIE-Lab kart çıktısı)

| Kategori | Örnek | AUROC (sağlama karşı) | Eşikte yakalama (Recall) | Medyan skor | Min – Maks skor |
|---|---:|---:|---:|---:|---:|
| **Sağlam** *(negatif)* | 28 | — | Yanlış alarm: **0/28 (%0)** | 0.095 | -0.040 – 0.499 |
| **Renk lekesi** | 19 | **1.0000** | 19/19 (**%100.0**) | 2.010 | 0.778 – 14.170 |
| **Kesik** | 17 | **1.0000** | 17/17 (**%100.0**) | 3.463 | 1.371 – 8.374 |
| **Delik** | 17 | **1.0000** | 17/17 (**%100.0**) | 3.307 | 0.848 – 10.853 |
| **Metal kirlenme** | 17 | **1.0000** | 17/17 (**%100.0**) | 3.178 | 0.941 – 5.613 |
| **İplik** | 19 | **1.0000** | 18/19 (**%94.7**) | 3.027 | 0.515 – 9.478 |

## Hata analizi: eşik altında kalan 1 kusur örneği

Şeffaflık amacıyla, karar eşiği (`0,710`) altında kalan tüm kusur görüntüleri aşağıda listelenmiştir:

| Dosya | Kusur türü | INT8 skor | Eşik (`0,710`) farkı |
|---|---|---:|---:|
| `hali_0061.jpg` | İplik | 0.5148 | -0.1948 |

**Gözlem (v1 → v3 gerçek donanım iyileşmesi):** `v1` hata analizinde kaçan 7 kusurun 5'i düşük kontrastlı **Renk lekesi** (AUROC `0,9727`, 14/19), 2'si **İplik** (AUROC `0,9925`, 17/19) idi. `v3` heterojen mimarisinde C7x+MMA NPU yüksek frekanslı doku haritasını çıkarırken ARM Cortex-A53'te paralel çalışan küresel ışıktan bağımsız CIE-Lab (`Lab − ort(Lab)`) kolu eklenerek **tüm 5 kusur türünde `1,0000` AUROC** ve **88/89 (%98,9) yakalama** elde edildi (sağlam yanlış alarm hâlâ **0/28 = %0,0**). Eşik (`0,710`) altında yalnızca 1 adet sınır örnek kalmıştır.
