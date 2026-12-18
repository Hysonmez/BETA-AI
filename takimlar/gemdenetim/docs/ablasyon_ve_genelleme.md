# T3-GEM-O1 Donanım Ablasyonu ve Çoklu Endüstriyel Yüzey Doğrulaması

Bu rapor, GemDenetim mimarisinin geliştirilme sürecinde **gerçek T3 Gemstone O1 (`TI AM67A`, C7x DSP + MMA, `t3-gem-o1-edgeai 11.0-3`, `TIDL 11_00_06_00`, INT8, 22/22 düğüm)** üzerinde yürütülen kontrollü ablasyon deneylerini ve sektörler arası genelleme kanıtını belgelendirir. Tüm ölçümler gerçek donanım üzerinde yapılmıştır; başarısız ya da daha yavaş çıkan adaylar gizlenmeden raporlanmıştır.

> **Sızıntısızlık kuralı:** Tüm deneylerde eğitim yalnızca sağlam eğitim görüntülerinden, karar eşiği ise yalnızca sağlam eğitim+doğrulama görüntülerinden belirlenmiştir; test seti eğitim veya eşik seçiminde hiç kullanılmamıştır.

---

## 1. Mimari ve Skorlama Ablasyonu (MVTec AD *carpet*, gerçek `o1-05` / `o1-02` INT8)

| Deney | Öğrenci Mimarisi | TIDL GMAC | Dayanım Artırma | Skorlama | Görüntü AUROC | F1 | Yanlış Alarm | Model (ms) | Uçtan Uca FPS | RAM (MB) | Sonuç |
|---|---|---:|:---:|---|---:|---:|---:|---:|---:|---:|---|
| **`v1` (varsayılan)** | `PDN-S` (`128-256-256`) | 46,1 | Hayır | `1×1 max` | **0,9926** | **0,959** | **%0,0** | **71,3** | **13,26** | 287 | **Seçildi** |
| `v1 + 3×3 havuz` | `PDN-S` (aynı INT8 harita) | 46,1 | Hayır | `3×3 ort.` | **0,9930** | — | — | **71,3** | **13,26** | 287 | Destek eklendi (`<0,05 ms`) |
| `v2a` (`PDN-Asym`) | `PDN-Asym` (`64-128-128`) | **30,9** (-%33) | Evet | `3×3 ort.` | 0,9643 | 0,928 | %0,0 | 83,0 | 11,43 | **241** | **Elendi** |
| `v2b` (Alan Dayanımlı) | `PDN-S` (`128-256-256`) | 46,1 | Evet (%45) | `3×3 ort.` | 0,9819 | 0,928 | %0,0 | 71,4 | 13,19 | 285 | Dayanım profili |

### Kritik Donanım–Algoritma Bulguları
1. **Daha az FLOP daha hızlı çıkarım anlamına gelmiyor (`v2a` `PDN-Asym`, Rudolph vd., WACV 2023 esinli):**
   - Öğrenci kanallarını yarıya indirerek (`64-128-128`) öğrenci hesap yükünü **%66**, toplam grafiği **%33** (`46,1 → 30,9 GMAC`), RAM kullanımını `287 → 241 MB` ve soğuk başlangıcı `854 → 645 ms` düşürdük.
   - Ancak gerçek AM67A C7x+MMA silisyumunda model gecikmesi **71,3 ms'den 83,0 ms'ye çıktı** (`13,26 → 11,43 FPS`). Nedeni: TI AM67A MMA (`64×64` 8-bit sistolik dizi) simetrik `128/256` kanal döşemesinde en yüksek verime ulaşırken, daraltılmış asimetrik katmanlarda döşeme paralelliği düşmektedir. Bu nedenle teorik FLOP varsayımı yerine gerçek donanım ölçümü esas alınarak tam `PDN-S` korundu.
2. **PatchCore esinli `3×3` yerel komşuluk skorlaması (Roth vd., CVPR 2022):**
   - Aynı `v1` INT8 haritasında tek piksel `max()` yerine `<0,05 ms` maliyetli `3×3` yerel ortalama (`src/model.py::harita_skoru`) kullanıldığında gerçek `o1-05` INT8 AUROC **`0,9926 → 0,9930`** oldu ve sağlam görüntü üst sınırı `0,499 → 0,286`'ya daraldı.

---

## 2. Çevre Dayanımı Ablasyonu (`v1` vs `v2b`, gerçek `o1-05` INT8, 117 × 6)

İlk donanım testimizde ([dayanim_ve_stres.md](dayanim_ve_stres.md)) `v1`'in odak kaymasında (`bulanik_3x3`, FPR `%21,4`) ve yüksek ışıkta (`aydinlik_20`, FPR `%14,3`) yanlış alarm ürettiğini tespit ettik. `training/egitim.py --dayanim` ile adımların %45'inde ışık/kontrast/odak/gürültü artırması uygulanarak eğitilen `v2b` gerçek `o1-05` kartında ölçüldü:

| Koşul (117 görüntü, T3-GEM-O1 INT8) | `v1` AUROC | `v1` Yanlış Alarm | `v2b` AUROC | `v2b` Yanlış Alarm | Değişim |
|---|---:|---:|---:|---:|---|
| `orijinal` (kontrollü fabrika ışığı) | **0,9926** | %0,0 | 0,9819 | %0,0 | Kontrollü ışıkta `v1` önde |
| `karanlik_20` (×0,80) | **0,9960** | %0,0 | 0,9894 | %0,0 | İkisinde de %0 yanlış alarm |
| **`aydinlik_20` (×1,20)** | 0,9693 | %14,3 (4/28) | **0,9731** | **%10,7 (3/28)** | **AUROC +0,0038 · FPR −%25** |
| `kontrast_80` (×0,80) | **0,9874** | %0,0 | 0,9827 | %0,0 | İkisinde de %0 yanlış alarm |
| **`bulanik_3x3` (odak kayması)** | 0,9837 | **%21,4 (6/28)** | **0,9890** | **%0,0 (0/28!)** | **AUROC +0,0053 · FPR %21,4 → %0,0** |
| `gurultu_s5` (σ=5) | **0,9944** | %0,0 | 0,9829 | %0,0 | İkisinde de %0 yanlış alarm |

**Mühendislik sonucu:** Odak kayması yanlış alarmları **%21,4'ten %0,0'a** indirildi; karşılığında temiz ışıkta klasik doğruluk–dayanım dengesi (`0,9926 → 0,9819`) gözlendi. Bu nedenle kontrollü hat aydınlatması için `v1` varsayılan bırakıldı; titreşimli/değişken ışıklı hatlar için `--dayanim` eğitim profili hazırlandı.

---

## 3. Çoklu Endüstriyel Yüzey Kanıtı (Sektörler Arası Genellenebilirlik)

"Kodda kumaşa özel bir şey yoktur; yalnızca sağlam veri değişerek başka bir üretim hattına geçilir" iddiamızı **hiçbir kod satırı değiştirmeden**, tamamen farklı bir sektör olan **seramik karo (MVTec AD *tile*)** üzerinde gerçek **`o1-05`** C7x+MMA donanımında doğruladık:

| Endüstriyel Yüzey (MVTec AD) | Eğitim (Yalnız Sağlam) | Test (5 Kusur Türü) | FP32 AUROC | **Gerçek `o1-05` INT8 AUROC** | **AP** | **F1** | **Yanlış Alarm** | **FPS (Model ms)** | **C7x+MMA** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tekstil (*carpet*)** | 250 + 30 | 117 *(renk, kesik, delik, metal, iplik)* | 0,9920 | **0,9926** | 0,9973 | **0,959** | **0/28 (%0,0)** | **13,26** (71,3 ms) | **22/22** |
| **Seramik Karo (*tile*)** | 200 + 30 | 117 *(çatlak, tutkal, gri çizik, yağ, pürüz)* | 0,9986 | **0,9921** | 0,9971 | **0,950** | **0/33 (%0,0)** | **13,19** (71,4 ms) | **22/22** |

Sıfır kusur etiketiyle ve tek bir satır kod değişikliği olmadan iki farklı endüstriyel sektörde **>0,992 gerçek donanım INT8 AUROC**, **%0,0 yanlış alarm** ve **13,2 FPS** elde edilmiştir.
