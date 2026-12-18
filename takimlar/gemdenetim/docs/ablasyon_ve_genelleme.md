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
| **`aydinlik_20` (×1,20)** | 0,9693 | %14,3 (4/28) | **0,9731** | **%10,7 (3/28)** | **AUROC +0,0038 · 4/28 → 3/28 (küçük örneklemde sınırlı fark)** |
| `kontrast_80` (×0,80) | **0,9874** | %0,0 | 0,9827 | %0,0 | İkisinde de %0 yanlış alarm |
| **`bulanik_3x3` (odak kayması)** | 0,9837 | **%21,4 (6/28)** | **0,9890** | **%0,0 (0/28!)** | **AUROC +0,0053 · FPR %21,4 → %0,0** |
| `gurultu_s5` (σ=5) | **0,9944** | %0,0 | 0,9829 | %0,0 | İkisinde de %0 yanlış alarm |

**Mühendislik sonucu:** Odak kayması yanlış alarmları **%21,4'ten %0,0'a** indirildi; karşılığında temiz ışıkta klasik doğruluk–dayanım dengesi (`0,9926 → 0,9819`) gözlendi. Bu nedenle kontrollü hat aydınlatması için `v1` varsayılan bırakıldı; titreşimli/değişken ışıklı hatlar için `--dayanim` eğitim profili hazırlandı.

---

## 3. Çoklu Endüstriyel Yüzey Kanıtı (3 Farklı Sektör · Stüdyo + Gerçek Fabrika Hattı)

"Kodda kumaşa özel bir şey yoktur; yalnızca sağlam veri değişerek başka bir üretim hattına geçilir" iddiamızı **hiçbir kod satırı değiştirmeden**, hem ikinci bir laboratuvar yüzeyinde (**seramik karo — MVTec AD *tile***) hem de laboratuvar olmayan **gerçek bir elektrik komütatör fabrikasının canlı üretim hattından çekilmiş 3.335 görüntülük `KolektorSDD2`** (*Božič vd., Computers in Industry 2021*) veri setinde gerçek **`o1-05` / `o1-10`** C7x+MMA donanımında doğruladık:

| Endüstriyel Yüzey / Ortam | Eğitim (Yalnız Sağlam) | Test Örnekleri | FP32 AUROC | **Gerçek O1 INT8 AUROC** | **AP** | **F1 / Doğruluk** | **Yanlış Alarm** | **FPS (Model ms)** | **C7x+MMA** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Tekstil (*MVTec carpet*, stüdyo)** | 250 + 30 | 117 *(5 kusur türü)* | 0,9920 | **0,9926** | 0,9973 | **0,959** / %94,0 | **0/28 (%0,0)** | **13,26** (71,3 ms) | **22/22** |
| **2. Seramik Karo (*MVTec tile*, stüdyo)** | 200 + 30 | 117 *(5 kusur türü)* | 0,9986 | **0,9921** | 0,9971 | **0,950** / %93,2 | **0/33 (%0,0)** | **13,19** (71,4 ms) | **22/22** |
| **3. Metal Komütatör (*KolektorSDD2*, gerçek fabrika hattı)** | 1.935 + 150 | **1.004** *(894 sağlam + 110 kusurlu)* | 0,9564 *(1×1: 0,9617)* | **0,9435** | 0,7651 | 0,672 / **%91,9** | %6,0 *(esik %99)* | **13,66** (71,3 ms) | **22/22** |

**Şeffaf mühendislik yorumu:**
- Laboratuvar ortamındaki tekstil (`0,9926`) ve seramik (`0,9921`) yüzeylerde INT8 nicemleme sıfıra yakın kayıpla çalışırken, gerçek üretim hattı gürültüsü, metal parlamaları ve 2–5 piksellik mikro çizikler içeren **1.004 görüntülük `KolektorSDD2`** setinde hiçbir kusur etiketi kullanmadan **0,9435 gerçek donanım INT8 AUROC** ve **%91,9 doğruluk** elde edilmiştir (`13,66 FPS`, `285 MB` RAM, `45,9 °C`).
- `KolektorSDD2`'de FP32→INT8 arası `-0,0129` AUROC farkı ve `1×1` (`0,9617`) > `3×3` (`0,9564`) ilişkisi, çok ince metal çiziklerde yüksek dinamik aralıklı (veya 1×1 tepe duyarlı) skorlamanın neden önemli olduğunu gerçek fabrika verisiyle ortaya koymaktadır.

---

## 4. Donanım Verimliliği ve C7x+MMA Kullanım Analizi (Gerçek `o1-05`, `debug_level=1`)

T3 Gemstone O1 (`TI AM67A / J722S`) yongasında iki adet C7x DSP + MMA çekirdeği (toplam 4 TOPS; tek çekirdek `C7x_1+MMA` = **2,0 TOPS** INT8 tepe gücü, 1,0 GHz saat) bulunur. TI TIDL 11.0 tek bir model çıkarımını tek C7x çekirdeğinde (`C7x_1`) yürütür. `46,112 GMAC` = **`92,224 GOPS`** (INT8 çarpma+toplama = 2 işlem) için gerçek `o1-05` donanım döngü sayaçları (`debug_level=1`, 26 katman) aşağıdaki verimliliği vermiştir:

### 4.1 Optimizasyon Öncesi → Sonrası Etkin NPU Verimi

| Aşama (`o1-05` C7x+MMA, 22/22 düğüm) | C7x Çekirdek Süresi | Model Süresi (IPC dahil) | Etkin Hesap Gücü (Saf C7x / Uçtan Uca) | Tek-Çekirdek C7x+MMA Verimi (`2,0 TOPS` tepe) |
|---|---:|---:|---:|---:|
| İlk derleme (`AvgPool 1×1` skaler darboğaz) | 294,36 ms | 298,20 ms | 0,313 / 0,309 TOPS | %15,7 / %15,5 |
| **Optimize sürüm (`Add(b, a)` vektörize)** | **67,48 ms** (`67.478.152` döngü) | **71,23 ms** | **1,367 / 1,295 TOPS** | **%68,3 / %64,7** (**4,35× artış!**) |

### 4.2 Ağır Katmanlarda MMA Doygunluğu ve Bellek/DMA Yükü (`o1-05` döngü sayaçları)

| Katman (`o1-05` `debug_level=1`) | İşlem Yükü | Toplam Süre (ms) | Saf Çekirdek Oranı | Etkin Hesap (TOPS) | MMA Tepe Verimi |
|---|---:|---:|---:|---:|---:|
| Öğretmen `conv2` (`128→256, 5×5`, K8) | 12,59 GMAC (25,18 GOPS) | 13,81 | **%98,5** | **1,82 TOPS** | **%91,2** |
| Öğrenci `conv2` (`128→256, 5×5`, K9) | 12,59 GMAC (25,18 GOPS) | 13,81 | **%98,4** | **1,82 TOPS** | **%91,2** |
| Öğretmen `conv4` (`256→384, 5×5`, K18) | 7,71 GMAC (15,42 GOPS) | 9,47 | **%94,3** | **1,63 TOPS** | **%81,4** |
| Öğrenci `conv4` (`256→384, 5×5`, K19) | 7,71 GMAC (15,42 GOPS) | 9,18 | **%96,5** | **1,68 TOPS** | **%84,0** |
| Öğretmen & Öğrenci `conv3` (`256→256, 3×3`, K14–15) | 2× 2,12 GMAC | 2× 2,48 | **%94,7** | **1,71 TOPS** | **%85,5** |
| Fark kopyası `Add(b, a)` (K23, eski `AvgPool 1×1`) | — | **0,179** *(eski: 227,2)* | %51,4 | — | **%0,26** süre payı |
| **OpenVX / ARM↔C7x IPC ek yükü** | — | **3,75** (`71,23 − 67,48`) | — | — | **%5,3** model payı |

### 4.3 Kart Kaynak Bütçesi ve Çoklu-Hat Ölçeklenebilirliği

| Kaynak (T3 Gemstone O1) | Ölçülen Kullanım | Toplam Kapasite | Kullanım Oranı | Mühendislik Yorumu |
|---|---:|---:|---:|---|
| `C7x_1 + MMA` (NPU) | 1,367 TOPS (`67,48 ms`) | 2,0 TOPS (tek çekirdek) | **%68,3** *(tepe %91,2)* | 22/22 düğüm NPU'da, sıfır CPU düşüşü |
| `C7x_2 + MMA` (2. NPU) | 0 | 2,0 TOPS | **%0,0** | Paralel 2. kamera hattı için tamamen boş (~26 FPS toplam potansiyel) |
| ARM Cortex-A53 (4 çekirdek) | %11 (`4,11 ms` ön+son işleme) | %400 | **%2,8** | %97,2 CPU payı PLC/SCADA ve web konsolu için serbest |
| Sistem Belleği (RAM) | 287 MB (`10,19 MiB` DMA havuzu) | 4.096 MB | **%7,0** | 2.000 karede +0,25 MB (sıfır sızıntı) |
| SoC Sıcaklığı | 43,6–46,1 °C | 105 °C (Tj_max) | — | **>58 °C** termal pay, sıfır frekans kısılması |
