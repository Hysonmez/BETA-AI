# Sağlamlık ve üretim eşiği: ayrıntılı tablolar

**Ölçüm yeri:** Bu sayfadaki bütün sayılar kartta (O1) değil, ayrı bir bilgisayarda (Raspberry Pi 5) CPU ile ölçüldü: teslim edilen tidl16 modelinin ONNX parçaları TIDL olmadan onnxruntime CPUExecutionProvider ile FP32 çalıştırıldı (19.12.2026, `nice -n 10`, 4 süreç × 1 iş parçacığı). Model ve `src/` değişmedi, yalnızca ölçüm yapıldı.

Bu klasördeki dosyalar: `pcbN.csv` ham skorlar (sütunlar: aşama, ad, kaynak, etiket, test-seti'nde mi, koşul, skor), `kart_canli_skor_k2112.csv` kartta canlı modda kaydedilen 32 skor, `olc2.py` ölçüm, `analiz2.py` ve `analiz3.py` tablolar. Yeniden üretme (takım klasöründen, numpy ile): `CIKTI=docs/kanit/saglamlik python3 docs/kanit/saglamlik/analiz2.py` ve `analiz3.py`. Ölçümün kendisi: `PAKET=. VISA=<VisA kökü> python3 docs/kanit/saglamlik/olc2.py` (tidl16 modelinin ONNX parçaları açılmış olmalı).

## Hangi graf, neden?

Teslim paketinin `model/tidl16_pcbN` ONNX parçaları (öğretmen ve öğrenci parçaları, AE ve `cikarim.py` son işlemi), TIDL olmadan CPU'da FP32 olarak çalıştırıldı. Kartla en tutarlı seçenek bu:
- Kartta TIDL haritası ile aynı parçaların CPU FP32 haritası arasındaki korelasyon ≥ 0,999 (`kanit/korelasyon_tidl16_fp32.csv`).
- Test-seti'nde PCB başına görüntü AUROC (CPU / kart): 0,9889 / 0,9867, 0,9878 / 0,9867, 0,9867 / 0,9867, 0,9922 / 0,9922. Fark PCB başına en fazla 1 normal-kusurlu çifti.
- Kartta canlı modda skoru kaydedilen 32 görüntüde (18.12, tidl16; `kart_canli_skor_k2112.csv`) Pearson korelasyonu 0,99998, ortanca |fark| 0,010, en büyük |fark| 0,090 (göreli %11, yüksek skorlu bir kusurluda). Teslim eşiğinde karar uyuşmazlığı **0/32**.
- Not: Kartın 240 görüntülük görüntü başı tahmin dosyası (`tahminler.csv`) depoda yok. `calistir.py` çıktısında yalnızca özetler var. Bu yüzden görüntü başı tutarlılık 32 canlı görüntüyle sınırlı.

## 1) Üretim kararı: eşik yalnızca doğrulama normallerinden

Eşik = ort + 3σ. Bu değer, VisA eğitim bölümünden ayrılmış ve ağın eğitimde görmediği 90 normal doğrulama karesinden hesaplandı (`esikler.json` → `tidl16`, kartta kullanılan eşik). Test etiketleri kullanılmadı. Pi'de aynı kareler yeniden skorlandığında ort+3σ eşiği %1,5–3,5 daha düşük çıktı (PC ile Pi arasındaki onnxruntime farkı). Tablolarda teslim eşiği kullanıldı.

### Eşik ve karar (test-seti, PCB başına 30 normal + 30 kusurlu)

| PCB | Eşik (esikler.json, kartta kullanılan) | Pi'de yeniden ort+3σ | TP | FN | FP | TN | Duyarlılık | Yanlış alarm | Kesinlik | F1 | Doğr. normallerde yanlış alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PCB1 | 0,4089 | 0,4005 | 28 | 2 | 3 | 27 | 0,93 | 0,10 | 0,90 | 0,92 | 1/90 |
| PCB2 | 0,6200 | 0,6052 | 23 | 7 | 0 | 30 | 0,77 | 0,00 | 1,00 | 0,87 | 2/90 |
| PCB3 | 0,4177 | 0,4044 | 25 | 5 | 1 | 29 | 0,83 | 0,03 | 0,96 | 0,89 | 1/90 |
| PCB4 | 0,3113 | 0,3054 | 29 | 1 | 3 | 27 | 0,97 | 0,10 | 0,91 | 0,94 | 2/90 |
| **Toplam** | | | 105 | 15 | 7 | 113 | 0,88 | 0,06 | 0,94 | 0,91 | |

### Kaçan kusur 0 için eşik ve bedeli

| PCB | Görüntü AUROC (CPU) | Kaçan 0 eşiği (test kusurlu en küçük skor) | Test yanlış alarm | Doğr. normallerde yanlış alarm | Eşik/teslim eşiği |
|---|---|---|---|---|---|
| PCB1 | 0,9889 | 0,3208 | 4/30 | 6/90 | 0,78 |
| PCB2 | 0,9878 | 0,2190 | 8/30 | 20/90 | 0,35 |
| PCB3 | 0,9867 | 0,2210 | 8/30 | 14/90 | 0,53 |
| PCB4 | 0,9922 | 0,2777 | 4/30 | 3/90 | 0,89 |

### Kaçan kusurların skorları (teslim eşiğinde FN)

- pcb1: FN [('pcb1_109', 0.321), ('pcb1_237', 0.324)] | FP [('pcb1_144', 0.424), ('pcb1_166', 0.525), ('pcb1_193', 0.409)]
- pcb2: FN [('pcb2_035', 0.579), ('pcb2_053', 0.301), ('pcb2_126', 0.581), ('pcb2_127', 0.477), ('pcb2_164', 0.219), ('pcb2_223', 0.385), ('pcb2_234', 0.392)] | FP []
- pcb3: FN [('pcb3_018', 0.405), ('pcb3_027', 0.332), ('pcb3_095', 0.347), ('pcb3_099', 0.341), ('pcb3_183', 0.221)] | FP [('pcb3_196', 0.451)]
- pcb4: FN [('pcb4_110', 0.278)] | FP [('pcb4_102', 0.321), ('pcb4_138', 0.542), ('pcb4_178', 0.345)]

### Kart (tidl16, o1-xx canlı mod) ile CPU grafı tutarlılığı

n=32, korelasyon 0.99998, en büyük |fark| 0.0898, ortanca |fark| 0.0104, en büyük göreli fark 0.1096, karar uyuşmazlığı 0/32

**Uyarı:** "Kaçan kusur 0" eşiği test-seti kusurlularının en küçük skoruna göre seçildi, yani **testten öğrenilmiş iyimser bir alt sınırdır**. Üretimde bu şekilde seçilemez. Yalnızca bedeli göstermek için verildi: 4 PCB toplamında yanlış alarm 7/120'den **24/120'ye** çıkıyor (%20). Doğrulama normallerinde yanlış alarm 6 ile 90 arasında: 3/90 – 20/90. Kaçan kusurların çoğu eşiğin hemen altında (PCB2'de 0,58 / 0,62).

Testten bağımsız seçenekler (eşik yine yalnızca 90 doğrulama normalinden seçildi):

| Eşik kuralı | Kaçan kusur (FN) | Duyarlılık | Yanlış alarm (FP) | YAO | F1 |
|---|---|---|---|---|---|
| ort+3σ (teslim) | 15 | 0,88 | 7 | 0,06 | 0,91 |
| ort+2σ | 6 | 0,95 | 10 | 0,08 | 0,93 |
| doğr. p95 | 7 | 0,94 | 10 | 0,08 | 0,93 |
| doğr. en büyük | 32 | 0,73 | 2 | 0,02 | 0,84 |
| doğr. p90 | 2 | 0,98 | 13 | 0,11 | 0,94 |

Yorum: Teslim kuralı (ort+3σ) yanlış alarmı düşük tutuyor (%6) ama 120 kusurlunun 15'ini kaçırıyor. Doğrulama p90'ı ise testten bağımsız kalarak kaçan kusuru 2/120'ye indiriyor, karşılığında yanlış alarm %11'e çıkıyor. Kaçırılan kusurun pahalı olduğu bir hatta p90/ort+2σ daha doğru seçim olur. Teslim paketi ort+3σ ile kaldı; çalışma noktası `esik_hesapla.py` kuralı değiştirilerek seçilebilir. Her oran 120 görüntüye dayanıyor. Örneğin 15/120 için %95 Wilson aralığı yaklaşık %8–20.

## 2) Sağlamlık: bozulmalarda görüntü AUROC

**Örnekleme ve belirsizlik:** VisA PCB1–4 test bölümünden PCB başına **80 görüntü** alındı (40 normal + 40 kusurlu; 20N+20K `test-seti/` içinde, 20N+20K dışında; sabit tohumla karıştırılmış dengeli sıra). Her görüntüde 16 koşul ölçüldü, toplam 5.120 çıkarım. Ölçüm 200 görüntü/PCB olarak planlanmıştı, sessiz saat nedeniyle 80'de kesildi. Ön işlem: orijinal → uzun kenar 512 → bozulma → JPEG q92 (jpeg koşullarında q50/q30) → 256. `test-seti/` hazırlığıyla aynı zincir kullanıldı. Döndürme ve öteleme yansıtmalı dolgu ile uygulandı. Gürültü σ=10 gri düzeyi, görüntüye bağlı tohumla üretildi.
Güven aralığı: PCB içinde normal ve kusurlu ayrı ayrı yeniden örneklendi (tabakalı bootstrap, 1.000 tekrar), 4 PCB ortalaması alındı. Δ'nın aralığı eşli: aynı görüntülerde temiz koşula göre. PCB başına tek değerler 20N+20K'ye dayandığından ±0,05–0,10 oynayabilir. Asıl yorum 4 PCB ortalamasına dayanıyor.

### Bozulma AUROC, 4 PCB ortalaması, %95 bootstrap GA (n: pcb1 40N+40K, pcb2 40N+40K, pcb3 40N+40K, pcb4 40N+40K)

| Koşul | Ort. AUROC | %95 GA | Δ temiz | Δ'nın %95 GA'sı (eşli) |
|---|---|---|---|---|
| temiz | 0,992 | 0,984–0,997 |  |  |
| parlak+20 | 0,891 | 0,853–0,923 | -0,101 | -0,138 – -0,068 |
| parlak-20 | 0,903 | 0,868–0,935 | -0,089 | -0,122 – -0,059 |
| parlak+40 | 0,655 | 0,601–0,706 | -0,337 | -0,390 – -0,286 |
| parlak-40 | 0,659 | 0,605–0,711 | -0,333 | -0,388 – -0,281 |
| kontrast0.7 | 0,852 | 0,814–0,891 | -0,140 | -0,179 – -0,101 |
| kontrast1.3 | 0,880 | 0,842–0,914 | -0,113 | -0,150 – -0,077 |
| bulanik1 | 0,888 | 0,853–0,918 | -0,105 | -0,139 – -0,074 |
| bulanik2 | 0,583 | 0,524–0,648 | -0,409 | -0,469 – -0,343 |
| gurultu10 | 0,955 | 0,928–0,977 | -0,037 | -0,060 – -0,018 |
| jpeg50 | 0,968 | 0,945–0,985 | -0,024 | -0,042 – -0,011 |
| jpeg30 | 0,814 | 0,772–0,854 | -0,178 | -0,219 – -0,141 |
| don+2 | 0,987 | 0,976–0,995 | -0,005 | -0,015 – 0,004 |
| don-2 | 0,978 | 0,962–0,989 | -0,014 | -0,024 – -0,006 |
| otele+8 | 0,942 | 0,916–0,965 | -0,050 | -0,075 – -0,027 |
| otele-8 | 0,983 | 0,970–0,993 | -0,009 | -0,019 – -0,001 |

### Bozulma görüntü AUROC — test-seti/ dahil (n: pcb1 20N+20K, pcb2 20N+20K, pcb3 20N+20K, pcb4 20N+20K)

| Koşul | PCB1 | PCB2 | PCB3 | PCB4 | Ort. | Δ temiz | Teslim eşiğinde duyarlılık / yanlış alarm (4 PCB) | Normal skor ortancası / temiz |
|---|---|---|---|---|---|---|---|---|
| temiz | 0,985 | 0,988 | 0,988 | 1,000 | **0,990** |  | 0,94 / 0,06 | 1,00 |
| parlak+20 | 0,800 | 1,000 | 0,907 | 0,922 | **0,907** | -0,083 | 0,97 / 0,47 | 2,05 |
| parlak-20 | 0,730 | 0,995 | 1,000 | 1,000 | **0,931** | -0,059 | 0,91 / 0,29 | 2,03 |
| parlak+40 | 0,532 | 1,000 | 0,772 | 0,352 | **0,664** | -0,326 | 1,00 / 0,90 | 12,85 |
| parlak-40 | 0,718 | 0,370 | 0,805 | 0,860 | **0,688** | -0,302 | 0,96 / 1,00 | 7,20 |
| kontrast0.7 | 0,970 | 0,995 | 0,565 | 0,983 | **0,878** | -0,112 | 0,94 / 0,60 | 2,90 |
| kontrast1.3 | 0,882 | 1,000 | 0,865 | 0,858 | **0,901** | -0,089 | 0,96 / 0,42 | 2,20 |
| bulanik1 | 0,593 | 0,995 | 0,965 | 0,995 | **0,887** | -0,103 | 1,00 / 0,86 | 4,24 |
| bulanik2 | 0,400 | 0,848 | 0,595 | 0,615 | **0,614** | -0,376 | 1,00 / 1,00 | 22,41 |
| gurultu10 | 0,955 | 0,988 | 0,932 | 0,990 | **0,966** | -0,024 | 0,91 / 0,30 | 2,18 |
| jpeg50 | 0,978 | 0,950 | 0,953 | 0,995 | **0,969** | -0,021 | 0,94 / 0,30 | 2,06 |
| jpeg30 | 0,940 | 0,895 | 0,495 | 0,885 | **0,804** | -0,186 | 0,97 / 0,75 | 4,07 |
| don+2 | 0,975 | 0,993 | 0,995 | 1,000 | **0,991** | 0,001 | 0,95 / 0,10 | 1,44 |
| don-2 | 0,973 | 0,975 | 0,988 | 1,000 | **0,984** | -0,006 | 0,94 / 0,11 | 1,55 |
| otele+8 | 0,802 | 0,995 | 0,938 | 1,000 | **0,934** | -0,056 | 0,91 / 0,19 | 1,17 |
| otele-8 | 0,983 | 0,983 | 0,985 | 0,995 | **0,986** | -0,004 | 0,93 / 0,14 | 1,15 |

### Bozulma görüntü AUROC — test-seti/ hariç (n: pcb1 20N+20K, pcb2 20N+20K, pcb3 20N+20K, pcb4 20N+20K)

| Koşul | PCB1 | PCB2 | PCB3 | PCB4 | Ort. | Δ temiz | Teslim eşiğinde duyarlılık / yanlış alarm (4 PCB) | Normal skor ortancası / temiz |
|---|---|---|---|---|---|---|---|---|
| temiz | 1,000 | 0,983 | 0,988 | 1,000 | **0,992** |  | 0,89 / 0,01 | 1,00 |
| parlak+20 | 0,642 | 0,993 | 0,950 | 0,880 | **0,866** | -0,126 | 0,96 / 0,41 | 1,93 |
| parlak-20 | 0,605 | 0,953 | 0,932 | 0,995 | **0,871** | -0,121 | 0,86 / 0,35 | 2,06 |
| parlak+40 | 0,445 | 0,925 | 0,735 | 0,468 | **0,643** | -0,349 | 1,00 / 0,93 | 13,20 |
| parlak-40 | 0,517 | 0,360 | 0,833 | 0,807 | **0,629** | -0,363 | 0,97 / 1,00 | 6,97 |
| kontrast0.7 | 0,830 | 0,978 | 0,492 | 0,988 | **0,822** | -0,171 | 0,93 / 0,62 | 4,15 |
| kontrast1.3 | 0,907 | 0,960 | 0,745 | 0,828 | **0,860** | -0,132 | 0,96 / 0,54 | 3,06 |
| bulanik1 | 0,598 | 0,975 | 0,990 | 0,998 | **0,890** | -0,102 | 1,00 / 0,88 | 4,33 |
| bulanik2 | 0,405 | 0,530 | 0,625 | 0,665 | **0,556** | -0,436 | 1,00 / 1,00 | 22,25 |
| gurultu10 | 0,995 | 0,953 | 0,828 | 1,000 | **0,944** | -0,049 | 0,93 / 0,24 | 2,41 |
| jpeg50 | 1,000 | 0,948 | 0,917 | 0,998 | **0,966** | -0,027 | 0,94 / 0,16 | 2,14 |
| jpeg30 | 0,955 | 0,838 | 0,527 | 0,958 | **0,819** | -0,173 | 0,97 / 0,75 | 4,42 |
| don+2 | 0,970 | 0,990 | 0,985 | 0,990 | **0,984** | -0,009 | 0,93 / 0,07 | 1,49 |
| don-2 | 0,995 | 0,948 | 0,945 | 0,998 | **0,971** | -0,021 | 0,90 / 0,05 | 1,61 |
| otele+8 | 0,895 | 0,950 | 0,958 | 0,998 | **0,950** | -0,042 | 0,88 / 0,14 | 1,26 |
| otele-8 | 1,000 | 0,983 | 0,965 | 0,973 | **0,980** | -0,012 | 0,91 / 0,07 | 1,18 |

### Bozulma görüntü AUROC — hepsi (n: pcb1 40N+40K, pcb2 40N+40K, pcb3 40N+40K, pcb4 40N+40K)

| Koşul | PCB1 | PCB2 | PCB3 | PCB4 | Ort. | Δ temiz | Teslim eşiğinde duyarlılık / yanlış alarm (4 PCB) | Normal skor ortancası / temiz |
|---|---|---|---|---|---|---|---|---|
| temiz | 0,993 | 0,989 | 0,987 | 0,999 | **0,992** |  | 0,91 / 0,04 | 1,00 |
| parlak+20 | 0,731 | 0,998 | 0,931 | 0,906 | **0,891** | -0,101 | 0,97 / 0,44 | 2,01 |
| parlak-20 | 0,676 | 0,975 | 0,963 | 0,998 | **0,903** | -0,089 | 0,89 / 0,32 | 2,03 |
| parlak+40 | 0,486 | 0,969 | 0,756 | 0,409 | **0,655** | -0,337 | 1,00 / 0,91 | 12,91 |
| parlak-40 | 0,626 | 0,364 | 0,812 | 0,834 | **0,659** | -0,333 | 0,97 / 1,00 | 7,08 |
| kontrast0.7 | 0,905 | 0,990 | 0,528 | 0,986 | **0,852** | -0,140 | 0,93 / 0,61 | 3,24 |
| kontrast1.3 | 0,897 | 0,983 | 0,789 | 0,848 | **0,880** | -0,113 | 0,96 / 0,48 | 2,45 |
| bulanik1 | 0,589 | 0,986 | 0,979 | 0,996 | **0,888** | -0,105 | 1,00 / 0,87 | 4,30 |
| bulanik2 | 0,395 | 0,698 | 0,614 | 0,627 | **0,583** | -0,409 | 1,00 / 1,00 | 22,40 |
| gurultu10 | 0,972 | 0,969 | 0,886 | 0,994 | **0,955** | -0,037 | 0,92 / 0,27 | 2,24 |
| jpeg50 | 0,989 | 0,952 | 0,935 | 0,996 | **0,968** | -0,024 | 0,94 / 0,23 | 2,10 |
| jpeg30 | 0,945 | 0,868 | 0,515 | 0,927 | **0,814** | -0,178 | 0,97 / 0,75 | 4,22 |
| don+2 | 0,974 | 0,993 | 0,989 | 0,994 | **0,987** | -0,005 | 0,94 / 0,09 | 1,48 |
| don-2 | 0,979 | 0,969 | 0,964 | 0,998 | **0,978** | -0,014 | 0,92 / 0,08 | 1,58 |
| otele+8 | 0,849 | 0,974 | 0,946 | 0,998 | **0,942** | -0,050 | 0,89 / 0,16 | 1,24 |
| otele-8 | 0,990 | 0,987 | 0,975 | 0,982 | **0,983** | -0,009 | 0,92 / 0,11 | 1,16 |

"Normal skor ortancası / temiz" sütunu, normal kartların skorunun bozulmayla kaç katına çıktığını gösteriyor. "Teslim eşiğinde" sütunu, temiz koşula göre seçilmiş eşikle yanlış alarmın ne kadar arttığını gösteriyor.

### Bulgular

- **Dayanıklı (Δ ≤ 0,02, GA sıfıra yakın):** ±2° döndürme, −8 px öteleme, JPEG q50. +8 px öteleme ve σ=10 gürültüde düşüş küçük ama anlamlı: −0,05 ve −0,04.
- **Orta düşüş (−0,09 ile −0,18):** parlaklık ±%20, kontrast ×0,7 / ×1,3, bulanıklık σ=1, JPEG q30. AUROC 0,85–0,90'da kalıyor ama sabit eşikte yanlış alarm %4'ten **%30–87'ye** çıkıyor. Normal skorlar 2–4 kat yükseliyor.
- **Çöküş:** parlaklık ±%40 (0,66) ve bulanıklık σ=2 (0,58, rastgeleye yakın). Normal skorlar 7–22 kat artıyor, eşikte her şey KUSURLU çıkıyor.
- **PCB'ye özgü:** PCB1 parlaklık ve bulanıklığa en duyarlı kart (±%20'de 0,68–0,73, σ=1'de 0,59). PCB3 kontrast ×0,7 ve JPEG q30'da yaklaşık 0,5'e düşüyor. PCB2 −%40 parlaklıkta 0,36 (sıralama ters dönüyor). PCB4 +%40'ta 0,41.
- `test-seti/` dahil ve hariç sonuçlar aynı yönde: temiz 0,990 / 0,992. Düşüşler hariç grupta biraz daha büyük ama n=20+20 belirsizliği içinde. Seçilen 60 görüntülük `test-seti/` sağlamlık açısından kolay bir alt küme gibi görünmüyor.

### Üretimde anlamı

EfficientAD normal görünümün dağılımını öğreniyor. Bu yüzden **ışık ve odak değişimini de "anomali" sayıyor**. Model mekanik konum hatasına (±2°, ±8 px) dayanıklı, fotometrik değişime ve odağa duyarlı. Sonuç olarak:
1. **Sabit ışık şart:** kapalı ışık kutusu ya da diffüz LED, pozlama ve beyaz denge kilitli. ±%20'lik bir ışık kayması bile sabit eşikte yanlış alarmı on katına çıkarıyor.
2. **Sabit odak ve mesafe:** sabit odaklı lens ya da kilitli otomatik odak ve fikstür. Hafif bulanıklık (σ=1) bile yanlış alarmı %87'ye çıkarıyor.
3. **Fikstür toleransı:** ±2° ve ±8 px (512 px'lik görüntüde ~%1,5) kabul edilebilir. Basit bir dayama/kılavuz yeterli, hassas hizalama gerekmiyor.
4. **Sıkıştırma:** ağ akışında JPEG kalitesi ≥ 50 olmalı. q30 kabul edilemez.
5. **Kurulumda ve ışık değişince eşiği yeniden kalibre et:** yerinde çekilmiş ~90 normal kareyle `esik_hesapla.py` çalıştırılır. Bu, sabit ışıkta kalan ofseti giderir ama değişken ışığı telafi etmez. Ayrıca bir "ortam bekçisi" önerilir: ortalama parlaklık ya da keskinlik (Laplasyen varyansı) kalibrasyon aralığının dışına çıkarsa karar verilmez, "görüntü uygunsuz" denir.

## Sınırlar

- Bozulma kümesi PCB başına 80 görüntü (200 planlanmıştı). PCB başına AUROC'lar 20N+20K/grup olduğu için kaba. 4 PCB ortalamasının %95 GA genişliği ±0,02–0,06.
- Bozulmalar sentetik (PIL). Gerçek kamera ışığı, yansıma ve hareket bulanıklığı farklı davranabilir. Sonuçlar yön gösterir, kamera düzeneğinde ölçüm yerine geçmez.
- Ölçüm kartta değil ayrı bir bilgisayarda (Raspberry Pi 5) CPU ile yapıldı. Kartla tutarlılık yukarıdaki kanıtlara dayanıyor; bozulmalı görüntülerde kart ayrıca ölçülmedi.
- Süre ölçülmedi (Pi paylaşımlı; görüntü × koşul başına ~18 sn, 1 iş parçacığı, nice 10).
