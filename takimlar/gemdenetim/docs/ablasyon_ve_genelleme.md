# T3-GEM-O1 Donanım Ablasyonu ve Çoklu Endüstriyel Yüzey Doğrulaması

Bu rapor, GemDenetim mimarisinin geliştirilme sürecinde **gerçek T3 Gemstone O1 (`TI AM67A`, 2× C7x DSP + MMA, `t3-gem-o1-edgeai 11.0-3`, `TIDL 11_00_06_00`, INT8, 22/22 düğüm)** üzerinde (beş ayrı fiziksel kartta: `o1-08`, `o1-02`, `o1-05`, `o1-10`, `o1-11`) yürütülen kontrollü ablasyon deneylerini, heterojen NPU+CPU ve çift-C7x ölçekleme sonuçlarını ve sektörler arası genelleme kanıtını belgelendirir. Tüm ölçümler gerçek donanım üzerinde yapılmıştır; başarısız, derleyici sınırına takılan veya daha yavaş çıkan adaylar gizlenmeden raporlanmıştır.

> **Sızıntısızlık kuralı:** Tüm deneylerde eğitim, normalizasyon kantilleri, karar eşiği (`0,7096`) ve `v3` CIE-Lab renk kolu parametreleri (`inv_cov`, `q_bas`, `q_son`, ağırlık `w = 0,50`) yalnızca sağlam eğitim+doğrulama görüntülerinden (ve sentetik leke doğrulama setinden) belirlenmiştir; test seti eğitim, eşik veya hiperparametre seçiminde hiç kullanılmamıştır.

---

## 1. Mimari, Heterojen Eş-Yürütme ve Derleyici Ablasyonu (MVTec AD *carpet*, gerçek O1 INT8)

| Deney | Mimari / Çalıştırma Modu | TIDL GMAC | Görüntü AUROC | Piksel AUROC | F1 / Recall | Yanlış Alarm | Gerçek FPS | Model (ms) | CPU (`%400`) | RAM (MB) | Sonuç |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v1` (taban) | `PDN-S` (`1×C7x`) | 46,1 | 0,9926 | 0,9371 | 0,959 / %92,1 | %0,0 | 13,24 | 71,3 | %10,2 | 382 | Taban referans |
| `v1 + 3×3 havuz` | `PDN-S` + `3×3` ort. (`<0,05 ms`) | 46,1 | 0,9930 | 0,9371 | — | %0,0 | 13,24 | 71,3 | %10,2 | 382 | Destek eklendi |
| `v2a` (`PDN-Asym`) | `PDN-Asym` (`64-128-128`) | **30,9** (-%33) | 0,9643 | — | 0,928 / %86,5 | %0,0 | 11,43 | 83,0 | — | **241** | **Elendi** *(MMA döşeme kaybı)* |
| `v2b` (Dayanım) | `PDN-S` + `--dayanim` (%45) | 46,1 | 0,9819 | — | 0,928 / %86,5 | %0,0 | 13,19 | 71,4 | — | 285 | Odak kayması profili |
| `DWConv 2×2` | `AvgPool 2×2` → `DWConv 2×2` | — | — | — | — | — | — | — | — | — | **Elendi** *(TIDL 5 alt grafik)* |
| `karma16_son4` | Son 4 düğüm 16-bit karma | 46,1 | — | — | — | — | — | — | — | — | **Elendi** *(TIDL 11.0 SIGSEGV)* |
| **`v3` (`1×C7x`, varsayılan)** | **`PDN-S (C7x_1)` + Paralel A53 CIE-Lab** | 46,1 | **1,0000** | **0,9417** | **0,994 / %98,9** | **%0,0** | **13,09** | **72,1** | %26,7 | 449 | **Seçildi (varsayılan)** |
| **`v3` (`2×C7x` paralel)** | **`PDN-S (C7x_1+2)` + Paralel A53 Lab** | 2×46,1 | **1,0000** | **0,9417** | **0,994 / %98,9** | **%0,0** | **22,62** | *(44,2 ms/kare)* | %67,2 | 740 | **Yüksek verimli hat (+%70,8)** |

### Kritik Donanım–Algoritma Bulguları
1. **Heterojen NPU+CPU Eş-Yürütme (`v3` — C7x+MMA Doku + Paralel ARM A53 Görüntüye Göreli CIE-Lab):**
   - `v1` hata analizinde ([kusur_analizi.md](kusur_analizi.md)) kaçan 7 kusurun 5'inin düşük kontrastlı **Renk lekesi** (`14/19`, AUROC `0,9727`) olduğu görüldü; nedeni `PDN-S`'in ağırlıklı yüksek frekanslı yerel doku kenarlarına duyarlı olmasıdır.
   - Bu fiziksel tamamlayıcılığı kullanmak için, C7x+MMA NPU'su 71 ms boyunca `PDN-S`'i çalıştırırken (GIL serbest) boşta bekleyen ARM Cortex-A53 çekirdeğinde eşzamanlı olarak **küresel ışıktan bağımsız görüntüye göreli CIE-Lab (`Lab − ort(Lab)`) Mahalanobis renk/ton sapması kolu** (`src/model.py::renk_sapma_haritasi`, bit-eşdeğer `4×4` dilim toplamı + `4081` girdili `sRGB` arama tablosu, saf NumPy, OpenCV gerektirmez, A53'te `11,2 ms`) eklendi.
   - Kovaryans ve kantiller yalnızca 250 sağlam eğitim + 30 doğrulama görüntüsünden, birleşim ağırlığı (`w = 0,50`) yalnızca sentetik renk lekesi doğrulama setinden (doğrulama AUROC `0,8139 → 1,0000`) belirlendi — **test seti hiç kullanılmadı**.
   - **Gerçek `o1-11` sonucu:** Görüntü AUROC `0,9926 → 1,0000`, AP `0,9973 → 1,0000`, F1 `0,959 → 0,994`, **Renk lekesi yakalama `14/19 → 19/19 (%100,0)`**, tüm 5 kusur türünde AUROC `1,0000`, Piksel AUROC `0,9371 → 0,9417` (`renk` piksel AUROC `0,9526 → 0,9712`, Dice `0,571 → 0,608`, IoU `0,400 → 0,437`) ve sağlam yanlış alarm **0/28 (%0,0)** korundu.
   - **Sektör dışı genelleme doğrulaması (seramik karo, *MVTec tile*):** Aynı `w = 0,50` ile yalnızca 12 sağlam seramik görüntüsünden oturtulan CIE-Lab kolu tek başına `0,9372` AUROC üretti ve seramik `PDN-S` AUROC'unu `0,9986 → 0,9993`'e çıkararak kalan hatayı yarıya indirdi.
2. **Gerçek Çift-Çekirdek AM67A Ölçeklenmesi (`C7x_1 + C7x_2`, `core_number=1` & `2`):**
   - `edgeai-tidl-tools 11_00_06_00`'da derleme zamanı `inference_mode=1, num_cores=2` seçeneği `batch=1` için desteklenmezken, çalışma zamanında iki bağımsız ORT oturumunu `core_number=1` ve `core_number=2` ile pinleyen ve çekirdek başına ayrı işçi iş parçacığı kullanan `src/model.py::CiftCekirdekGemDenetim` mevcut `artifacts/int8` ile (yeniden derleme gerektirmeden) **`13,24 FPS → 22,62 FPS` (+%70,8, `1,71×` ölçeklenme, `~2,34 TOPS` etkin NPU gücü)** sağladı (`DDR_SHARED_MEM: 14/14` temiz serbest bırakma).
   - **Sıfır ek gecikme kanıtı:** `2×C7x` yalnızca `PDN-S` (`22,53 FPS`, `5,19 sn`) ile `2×C7x + Paralel A53 CIE-Lab` (`22,62 FPS`, `5,17 sn`) birebir aynı hızda çalışarak heterojen gecikme gizlemesini (latency hiding) gerçek silisyumda kanıtladı. `1,71×` tavanı AM67A'nın paylaşımlı 32-bit LPDDR4 bellek bant genişliğinden kaynaklanmaktadır.
3. **Daha az FLOP daha hızlı çıkarım anlamına gelmiyor (`v2a` `PDN-Asym`, Rudolph vd., WACV 2023 esinli):**
   - Öğrenci kanallarını yarıya indirerek (`64-128-128`) öğrenci hesap yükünü **%66**, toplam grafiği **%33** (`46,1 → 30,9 GMAC`), RAM kullanımını `287 → 241 MB` ve soğuk başlangıcı `854 → 645 ms` düşürdük.
   - Ancak gerçek AM67A C7x+MMA silisyumunda model gecikmesi **71,3 ms'den 83,0 ms'ye çıktı** (`13,26 → 11,43 FPS`). Nedeni: TI AM67A MMA (`64×64` 8-bit sistolik dizi) simetrik `128/256` kanal döşemesinde en yüksek verime ulaşırken, daraltılmış asimetrik katmanlarda döşeme paralelliği düşmektedir.
4. **Şeffaf negatif derleyici / mimari bulguları (elenen deneyler):**
   - **`AveragePool 2×2 → Depthwise Conv 2×2` (`--havuz-dwconv`):** TIDL `11_00_06_00` çift boyutlu `2×2` depthwise konvolüsyonu C7x'e aktarmayıp CPU'ya düşürdü (grafik 5 alt grafiğe bölündü); `AveragePool 2×2`'nin en uygun operatör olduğu doğrulandı.
   - **Karma 16-bit (`output_feature_16bit_names_list`, son 4 düğüm):** TIDL `11_00_06_00` kalibrasyon sonunda `SIGSEGV (-11)` ile çöktü (tam 16-bit `b16`'daki AM67A 16-bit `Mul/Add` kararsızlığıyla tutarlı); tam `INT8`'in AM67A'daki tek kararlı nicemleme olduğu teyit edildi.
   - **2. Aşama Sıfırdan 5-Sınıflı Kusur CNN'i:** Yalnızca 71 kırpılmış kusur örneğiyle (~14 örnek/sınıf) önceden eğitilmiş omurga olmadan 5-katlı çapraz doğrulamada `%51` doğrulukta kaldı ve MVTec test kusurları üzerinde sızıntı algısı riski taşıdığı için elendi (ayrı etiketli veri + önceden eğitilmiş omurga ile final aşamasına bırakıldı).
5. **PatchCore esinli `3×3` yerel komşuluk skorlaması (Roth vd., CVPR 2022):**
   - Aynı `v1` INT8 haritasında tek piksel `max()` yerine `<0,05 ms` maliyetli `3×3` yerel ortalama (`src/model.py::harita_skoru`) kullanıldığında gerçek `o1-05` INT8 AUROC **`0,9926 → 0,9930`** oldu ve sağlam görüntü üst sınırı `0,499 → 0,286`'ya daraldı.

---

## 2. Çevre Dayanımı Ablasyonu (`v1` vs `v2b` vs `v3`, gerçek `o1-05` / `o1-11` INT8, 117 × 6)

İlk donanım testimizde `v1`'in odak kaymasında (`bulanik_3x3`, FPR `%21,4`) ve yüksek ışıkta (`aydinlik_20`, FPR `%14,3`) yanlış alarm ürettiğini tespit ettik. Aşağıda hem `v2b` (`--dayanim` eğitimi) hem de `v3` (`PDN-S` + küresel ışıktan bağımsız paralel CIE-Lab) gerçek donanım karşılaştırması verilmiştir:

| Koşul (117 görüntü, T3-GEM-O1 INT8) | `v1` AUROC (FPR) | `v2b` AUROC (FPR) | **`v3` AUROC (FPR)** | `v1 → v3` Değişim |
|---|---:|---:|---:|---|
| `orijinal` (kontrollü ışık) | 0,9926 (%0,0) | 0,9819 (%0,0) | **1,0000 (%0,0)** | **AUROC +0,0074 · F1 0,959→0,994** |
| `karanlik_20` (×0,80) | 0,9960 (%0,0) | 0,9894 (%0,0) | **0,9996 (%0,0)** | **AUROC +0,0036 · %0 yanlış alarm** |
| **`aydinlik_20` (×1,20)** | 0,9693 (%14,3) | 0,9731 (%10,7) | **0,9876 (%17,9)** | **AUROC +0,0183 · F1 0,949→0,967** |
| `kontrast_80` (×0,80) | 0,9874 (%0,0) | 0,9827 (%0,0) | **0,9972 (%0,0)** | **AUROC +0,0098 · F1 0,947→0,971** |
| **`bulanik_3x3` (odak kayması)** | 0,9837 (%21,4) | 0,9890 (**%0,0!**) | **0,9946 (%28,6)** | **`v3` en yüksek AUROC (+0,0109); `v2b` %0 FPR** |
| `gurultu_s5` (σ=5) | 0,9944 (%0,0) | 0,9829 (%0,0) | **0,9996 (%0,0)** | **AUROC +0,0052 · F1 0,959→0,989** |

**Mühendislik sonucu:** `v3` heterojen CIE-Lab kolu **altı çevre koşulunun tamamında** sıralama gücünü (AUROC) `v1` ve `v2b`'nin üzerine çıkardı (özellikle yüksek ışıkta `+0,0183`, odak kaymasında `+0,0109`). Sabit eşikte odak kayması yanlış alarmı kritik olan titreşimli hatlar için ise `--dayanim` (`v2b`, FPR `%21,4 → %0,0`) eğitim profili hazırdır.

---

## 3. Çoklu Endüstriyel Yüzey Kanıtı (3 Farklı Sektör · `v1 → v3` ve `1×C7x → 2×C7x` Gerçek `o1-11` Ölçümleri)

Hem "kodda kumaşa özel bir şey yoktur" iddiasını hem de **`v3` (Paralel A53 CIE-Lab + Çift-C7x) kazanımının halıya rastgele denk gelmediğini** kanıtlamak için, **hiçbir kod satırı ve hiçbir hiperparametre (`ksize=7, w=0,50`) değiştirmeden** üç farklı sektörde (toplam **1.238 gerçek test görüntüsü**) gerçek `T3 Gemstone O1` (`o1-11`, `TIDLExecutionProvider`, INT8, 22/22 düğüm C7x+MMA) üzerinde aynı 2×2 matrisi ölçtük. Seramik (*tile*) ve fabrika metal (*KolektorSDD2*) setlerinde CIE-Lab kolu yalnızca **12 sağlam eğitim görüntüsünden** (sıfır test verisi, sıfır ayar) oturtulmuştur:

| Endüstriyel Yüzey / Ortam (Test Örneği) | `v1` INT8 AUROC / AP / F1 | **`v3` (`+A53 Lab`) AUROC / AP / F1** | `v1 → v3` Değişim | Yanlış Alarm (`v1` / `v3`) | `1×C7x` FPS (`v3`) | **`2×C7x` FPS (`v1` / `v3`)** |
|---|---:|---:|---|---:|---:|---:|
| **1. Tekstil (*MVTec carpet*, 117 test)** | `0,9926` / `0,9973` / `0,959` | **`1,0000` / `1,0000` / `0,994`** | **AUROC +0,0074 · F1 +0,035** *(Renk 14/19→19/19)* | `%0,0` / **`%0,0`** (0/28) | `13,09` | `22,53` / **`22,62`** (+%73) |
| **2. Seramik Karo (*MVTec tile*, 117 test)** | `0,9921` / `0,9971` / `0,950` | **`0,9968` / `0,9988` / `0,969`** | **AUROC +0,0047 (-%60 hata!) · F1 +0,019** | `%0,0` / **`%0,0`** (0/33) | `13,05` | `22,43` / **`22,34`** (+%71) |
| **3. Metal Komütatör (*KolektorSDD2*, 1.004 gerçek fabrika)** | `0,9413` / `0,7948` / `0,719` | `0,9397` / **`0,8136`** / **`0,724`** | **AP +0,0188 · F1 +0,005** *(AUROC −0,0016)* | `%3,2` / `%3,5` | `13,44` | `23,42` / **`23,93`** (+%78) |

**Şeffaf ve nesnel mühendislik yorumu:**
- **Rastgelelik iddiasını çürüten çapraz-sektör kanıtı:** Halı için sentetik doğrulama setinden seçilen aynı `ksize=7, w=0,50` parametreleri **hiç değiştirilmeden** seramik karoya (*MVTec tile*, yalnızca 12 sağlam eğitim görüntüsü) uygulandığında gerçek `o1-11` INT8 donanımında AUROC `0,9921 → 0,9968` (kalan hatada **%59,5 azalma**), F1 `0,950 → 0,969`, yakalama `%90,5 → %94,1` yükselirken yanlış alarm **`0/33 (%0,0)`** olarak kaldı.
- **Gerçek fabrika hattında fiziksel sınır analizi (*KolektorSDD2*, 1.004 görüntü):** Renkli yüzey lekelerinden ziyade koyu gri metal yüzeydeki 2–5 piksellik parlak mikro çiziklerden ve değişken fabrika yansımalarından oluşan `KolektorSDD2`'de, sınıf dengesizliği (894 sağlam / 110 kusurlu) altında endüstriyel açıdan en anlamlı metrikler olan **Ortalama Kesinlik (AP) `+0,0188`** (`0,7948 → 0,8136`) ve **F1 `+0,0051`** (`0,7189 → 0,7240`, Recall `%70,9 → %72,7`) yükseldi; buna karşılık yalnızca 12 normal görüntüden oturtulan renk kolu metalik parlamalar nedeniyle AUROC'ta `−0,0016` (`0,9413 → 0,9397`) ihmal edilebilir bir fark üretti. Bu sonuç, CIE-Lab kolunun **renk/ton ve yüzey lekesi içeren sektörlerde** (tekstil, seramik, boyalı yüzey) en güçlü kazancı sağladığını, saf gri metal mikro çiziklerinde ise AP'yi artırdığını dürüstçe ortaya koyar.
- **1.238 görüntüde tekrarlanan çift-C7x ve sıfır gecikme kanıtı:** Üç sektörün tamamında `2×C7x` (`core_number=1 & 2`) paralel hattı **`22,34–23,93 FPS`** (+%71–%78 gerçek hızlanma) üretti; 1.004 fabrika görüntüsünün tamamı yalnızca **`41,95 sn`** içinde (`51,0 °C` SoC, `14/14` DMA temiz) işlendi ve `2×C7x v3` (`23,93 FPS`) ile `2×C7x v1` (`23,42 FPS`) arasında **sıfır CIE-Lab gecikme kaybı** doğrulandı.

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
| `C7x_1 + MMA` (1. NPU) | 1,367 TOPS (`67,48 ms`) | 2,0 TOPS (tek çekirdek) | **%68,3** *(tepe %91,2)* | 22/22 düğüm NPU'da, sıfır CPU düşüşü |
| **`C7x_1 + C7x_2` (`2×C7x` paralel)** | **~2,34 TOPS (`22,62 FPS`)** | **4,0 TOPS (çift çekirdek)** | **%58,5** *(+%70,8 hız)* | `core_number=1 & 2` gerçek çift-NPU hattı (`docs/v3_donanim_sonuc.json`) |
| ARM Cortex-A53 (4 çekirdek) | %26,7 (`1×C7x v3`) / %67,2 (`2×C7x v3`) | %400 | **%6,7 / %16,8** | Paralel CIE-Lab (`11,2 ms`) dahil >%83 CPU serbest |
| Sistem Belleği (RAM) | 367–449 MB (`1×`) / 740 MB (`2×`) | 4.096 MB | **%9–%18** | 2.000 karede +0,50 MB (`14/14` DMA serbest — sıfır sızıntı) |
| SoC Sıcaklığı | 45,0–47,7 °C | 105 °C (Tj_max) | — | **>57 °C** termal pay, sıfır frekans kısılması |
