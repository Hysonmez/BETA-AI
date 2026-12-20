# GEM-SWARM: İHA sürüsünde kart üstü bağlantı sağlığı ve tehdit tespiti

Dört İHA'lık bir sürüde haberleşme kanalını (RF ya da optik) seçen ve gerektiğinde güvenli inişe geçiren karar zincirinin yapay zekâ modellerini T3 Gemstone O1 üzerinde çalıştıran uçtan uca prototip: gerçek bir optik bağlantı düzeneğinden gelen sensör verisi O1'de sınıflandırılır, sonuç 3B sürü simülasyonunu canlı olarak yönetir.

## Problem ve kullanım senaryosu

Bir lider ve üç takipçiden oluşan İHA sürüsünde telemetri RF ile taşınır. RF karıştırıldığında ya da engellendiğinde sürü, kısa menzilli bir optik (LED → fotodiyot) bağlantıya geçmeli; ikisi de kullanılamıyorsa takipçiler güvenli iniş yapmalıdır. Bu kararların doğru verilebilmesi için her bağlantının o anki sağlığının bilinmesi gerekir:

- **Optik kanal sağlığı (ana model):** Fotodiyot sinyalinin 1 saniyelik istatistiklerinden ve ortam ışığından optik bağlantının SAĞLIKLI / BOZULMUŞ / KOPUK olduğunu sınıflandırır. Veri, O1'e bağlı gerçek düzenekten gelir.
- **RF bağlantı sağlığı:** Paket yaşı, kayıp oranı, gecikme ve sıra boşluğu gibi 9 öznitelikten RF bağlantısının durumunu sınıflandırır (eğitim ve test verisi RF kanal simülasyonundan).
- **İHA tespiti (YOLOv8n):** Takipçi F2'nin kamerasında ekip dışı bir İHA göründüğünde sürüye uyarı yayılır (kamera görüntüsü 3B dünyadan).

**Neden uçta?** Bu kararlar tam da bağlantının koptuğu anlarda gerekir; o anda bir yer istasyonuna ya da buluta ulaşmak mümkün değildir. Karar, İHA'nın üzerindeki kartta, internet olmadan ve milisaniyeler içinde verilmelidir. Bu projede üç modelin çıkarımının tamamı O1'de yapılır.

## Donanım düzeneği

![Optik bağlantı düzeneği](docs/duzenek.jpg)

- **Verici:** STM32 kartı, kırmızı LED'i saniyede 10 paket hızında sürer.
- **Alıcı:** Fotodiyot (STM32 ADC'si) ve BH1750 ortam ışığı sensörü (I2C) ikinci bir STM32'ye bağlıdır. Alıcı her saniye ADC ortalaması, standart sapma, tepe-tepe genlik, doygunluk sayısı, ortam ışığı (lux) ve alınan paket sayacını UART'tan gönderir.
- **O1 bağlantısı:** Alıcının UART'ı **FTDI FT232R** USB-UART dönüştürücüyle O1'in USB portuna bağlanır. Kartta `ftdi_sio` çekirdek sürücüsü olmadığından seri port, kullanıcı alanında `pyftdi` ile okunur.
- **Görüntüleme:** O1, Ethernet ile bir bilgisayara bağlıdır. Bilgisayarın tarayıcısı 3B sürü dünyasını O1'deki HTTP sunucusundan açar.

![Kart ve canlı çıktı](docs/kart_ve_ekran.jpg)

## Sistem mimarisi

![Optik, RF ve kamera verilerinin kartta işlenmesi ve tarayıcıya aktarılması](docs/mimari.png)

| Bileşen | Nerede çalışır |
|---|---|
| Optik model, RF modeli ve YOLOv8n çıkarımı | **T3-GEM-O1** (ARM Cortex-A53, onnxruntime) |
| STM32 raporlarının okunması ve özellik çıkarımı | T3-GEM-O1 |
| 3B dünya, uçuş ve kanal seçimi kuralları, simüle kamera karesi ve RF özniteliklerinin üretimi | Bilgisayar tarayıcısı (çıkarım yapılmaz) |

Resmi değerlendirme (`degerlendir.sh`) ve üç modelin çıkarımı tamamen T3-GEM-O1 üzerinde, internetsiz yapılır; başka bir bilgisayardan işlem desteği alınmaz. 3B dünya, RF ortamını ve kamerayı simüle eden tamamlayıcı bir deney ortamıdır. Model çalıştırmaz; kartın HTTP sunucusundan da sunulur ve kartın kendi tarayıcısında (`http://localhost:8080`) açılabilir.

![3B sürü dünyası](docs/3b_dunya.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (takım klasöründen). numpy ve onnxruntime Edge AI paketiyle hazır gelir; apt paketi gerekmez.
cd takimlar/gokturk-ai
sudo python3 -m pip install -r requirements.txt
sudo python3 -m pip install -r src/canli_gereksinimleri.txt    # yalnızca canlı düzenek için (pyftdi)

# Uygulamayı çalıştırma: düzenek FTDI ile bağlıyken; bilgisayardan http://<kart-ip>:8080 açılır
sudo python3 src/gemswarm_canli.py --port ftdi --baud 115200 --http 8080
# Düzenek yoksa: test-seti/optik.csv kaydını gerçek zamanlı oynatır (sürü ve modeller yine çalışır)
python3 src/gemswarm_canli.py --http 8080

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
cd ../..
sudo python3 olcum/calistir.py --takim gokturk-ai
```

Değerlendirme betiği yalnızca `degerlendir.sh` → `src/degerlendir.py` yolunu kullanır; düzenek, FTDI ve tarayıcı gerekmez. Tek başına çalıştırmak için: `TEST_SETI=test-seti CIKTI_DIZINI=cikti ./degerlendir.sh`.

## Model

Projede üç model vardır. Jüri değerlendirmesinin ana metriği, gerçek sensör verisi işleyen **optik kanal sağlığı modelinden** gelir; diğer iki modelin metrikleri `sonuc.json` içinde `ek_metrikler` altında raporlanır.

- **Mimari:**
  - Optik: RandomForest, 50 ağaç, en fazla 8 derinlik, 8 özellik (5 ham değer + şekil oranı, değişim katsayısı, doygunluk bayrağı).
  - RF bağlantı: RandomForest, 300 ağaç, en fazla 15 derinlik, 9 öznitelik.
  - İHA tespiti: YOLOv8n, giriş 640×640 (letterbox), tek sınıf (`iha`).
- **Model biçimi:** ONNX (IR 8, opset 17; ağaç modelleri `ai.onnx.ml` TreeEnsembleClassifier).
- **Model dosyaları:** `model/optik_rf_v2.onnx` (0,3 MB), `model/rf_baglanti.onnx` (14 MB), `model/iha_yolov8n.onnx` (13 MB); hepsi repoda.
- **Görev türü:** Optik ve RF: 3 sınıflı sınıflandırma (tablo verisi). İHA: nesne tespiti.
- **Başarım metriği ve gerekçesi:**
  - **Optik ve RF: macro-F1.** Sınıflar dengesiz (BOZULMUŞ azınlıkta) ve her sınıfın hatası ayrı bir yanlış karara yol açar; doğruluk, çoğunluk sınıfını iyi bilen bir modeli olduğundan iyi gösterir. Güvenlik açısından en tehlikeli hata (kopuk kanalı sağlam sanmak) ayrıca `optik_failed_as_healthy_rate` olarak raporlanır.
  - **İHA: mAP@0.5.** Nesne tespitinde standart ölçüdür; güven eşiğinden bağımsızdır. Canlı sistemin çalışma noktası (güven 0,2) için precision/recall da raporlanır.
- **Eğitim verisi:**
  - Optik: masaüstü düzenekte kaydedilen 10 oturum, 2575 saniyelik rapor (mesafe, açı, ortam ışığı, engel, kısmi engel ve karışık deneyler). Etiket, her 1 saniyelik pencerede paket teslim oranından (PDR) otomatik çıkarılır: PDR > %80 SAĞLIKLI, %30–80 BOZULMUŞ, < %30 KOPUK. Eğitimde bunlardan 8 oturum (2161 örnek) kullanıldı. Veri setinin tamamı paylaşılmadı; test için ayrılan oturumlar `test-seti/` içindedir.
  - RF: kendi yazdığımız RF kanal simülasyonu (gölgelenme, karıştırma, engel, kesinti senaryoları; 11 senaryo). 89.010 karar anı; koşu bazında %60 eğitim / %20 doğrulama / %20 test.
  - İHA: 3B dünyanın başsız tarayıcıda çalıştırılıp F2 kamerasından kare alınmasıyla üretilen 2304 sentetik kare (640×360) ve otomatik YOLO etiketleri. Koşu (bölge) bazında %70 / %15 / %15 ayrım.
- **Test verisi:** `test-seti/` içinde (ayrıntı: [test-seti/README.md](test-seti/README.md)).
  - `optik.csv`: eğitimde hiç kullanılmayan 2 kayıt oturumu, 414 rapor (237 SAĞLIKLI, 69 BOZULMUŞ, 108 KOPUK).
  - `rf_baglanti.csv`: eğitimde kullanılmayan 66 simülasyon koşusu, 17.802 karar anı.
  - `goruntuler/` + `etiketler/`: eğitimde kullanılmayan 8 koşudan 288 kare, 268 İHA kutusu (YOLO biçimi).
- **Eğitim süreci:** Hepsi bilgisayarda, CPU ile eğitildi; betikler `training/` altında ([training/README.md](training/README.md)).
  - Optik: `training/optik/egit_optik.py`, birkaç saniye. Hiperparametreler önceki çalışmada oturum-dışarıda (LOSO) doğrulamayla seçildi ve sabit tutuldu. Bu arama tüm oturumları gördüğü için test sonucu tamamen bağımsız sayılmamalıdır; model ağırlıkları ise test oturumlarını hiç görmedi. Aynı ayarlarla 10 katlı LOSO doğruluk ortalaması 0,898'dir.
  - RF: `training/rf_baglanti/` (simülasyon → öznitelik → eğitim → ONNX).
  - İHA: COCO ön-eğitimli YOLOv8n'den ince ayar, 12 epoch, CPU (`training/iha_tespiti/train.py`).
- **Hızlandırıcıya derleme:** Teslim edilen sürümde kullanılmıyor. YOLOv8n TIDL ile derlendi, ancak kartta çalıştırılamadı (ayrıntılar aşağıda, "Hızlandırıcı (TIDL) denemesi" bölümünde).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Üç modelin **tamamı CPU'da** (onnxruntime `CPUExecutionProvider`, ARM Cortex-A53) çalışır; C7x/MMA hızlandırıcısı kullanılmaz. Optik ve RF modelleri karar ağacı topluluklarıdır (`ai.onnx.ml` operatörleri) ve TIDL'in hızlandırdığı katman türlerinden değildir; bu sürümde CPU üzerinde değerlendirilirler. YOLOv8n için yapılan TIDL denemesi aşağıda anlatılıyor.
- **Hazır model kullanıldıysa:** YOLOv8n COCO ön-eğitimli ağırlıkları (Ultralytics, AGPL-3.0) ince ayarın başlangıç noktasıdır.

## İHA tespiti (YOLOv8n)

Sürüdeki takipçi F2'nin kamerası, ekip dışı bir İHA'yı (yabancı drone) arar. Tespit edilirse sürünün tamamına uyarı yayılır.

**Akış:**

1. 3B dünya, F2 kamerasının o anki karesini JPEG olarak karta gönderir (`POST /tespit`).
2. Kart, kareyi 640×640'a letterbox ile ölçekler ve `model/iha_yolov8n.onnx` modelini **kartın işlemcisinde** çalıştırır.
3. Güven eşiği 0,2 ve NMS 0,5 ile kutular seçilir, karta ait süreyle birlikte geri döner.
4. 3B dünya kutuları F2 kamera penceresinde çizer. Sürünün kendi İHA'larına denk gelen kutular ayıklanır. Ekip dışı bir İHA art arda iki karede aynı yerde görülürse sürüye uyarı gönderilir (tek karelik yanlış alarm süzülür; aynı uyarı 20 s içinde tekrarlanmaz).

**Veri ve eğitim:**

- 3B dünyanın F2 kamerasından alınan **2304 sentetik kare** ve otomatik üretilen kutu etiketleri; tek sınıf (`iha`).
- Ayrım koşu (bölge) bazında yapıldı: eğitimde kullanılan koşular test setinde yok.
- COCO ön-eğitimli YOLOv8n'den ince ayar (12 epoch, CPU). Betik: `training/iha_tespiti/train.py`.

**Test sonucu** (`test-seti/`: eğitimde kullanılmayan 8 koşudan 288 kare, 268 İHA kutusu):

| Metrik | Değer |
|---|---|
| mAP@0.5 | 0,6463 |
| Precision (güven ≥ 0,2) | 0,818 |
| Recall (güven ≥ 0,2) | 0,604 |
| F1 (güven ≥ 0,2) | 0,695 |
| Kartta çıkarım süresi (ortalama / p95) | 1078 ms / 1095 ms |
| Kartta uçtan uca (JPEG çözme + çıkarım + NMS) | 1101 ms (0,91 kare/s) |

Gecikmeler T3-GEM-O1'in CPU'sunda `degerlendir.sh` ile ölçüldü.

![YOLOv8n test seti örnekleri](docs/yolo_ornekler.jpg)

Görseldeki kareler kural ile seçildi (her test koşusunun ilk etiketli karesi), iyi sonuçlar ayıklanmadı. Görseli `training/iha_tespiti/ornek_tespit_gorseli.py` üretir.

**Yorum:**

- Model "İHA var" dediğinde büyük ölçüde haklı (precision 0,82). Ancak uzaktaki ve birkaç piksellik İHA'ların yaklaşık %40'ını kaçırıyor (recall 0,60).
- Uyarı için iki ardışık kare gerektiği için tek karelik yanlış tespitler sürüye ulaşmaz. Kaçırılan küçük hedefler ise İHA yaklaşıp büyüdükçe sonraki karelerde yakalanabilir; bu etki ayrıca ölçülmedi.
- Kartta saniyede yaklaşık 1 kare işleniyor. Optik bağlantı kararı 1 Hz geldiği için sistem ritmiyle uyumlu, ama hızlı hareket eden hedefler için yavaş. Hızlandırıcı denemesi bu yüzden yapıldı (aşağıda).
- Model ve veri sentetik; gerçek kamera görüntüsüne genellendiği gösterilmedi.

## Hızlandırıcı (TIDL) denemesi

Gemstone O1 üzerinde C7x/MMA hızlandırıcısını TI’ın hazır YOLOX modelleriyle doğruladık. Kendi YOLOv8n modelimizi TIDL için dönüştürdük. Dönüşüm sonrası 288 test görüntüsünde mAP@0.5 değeri 0,6463 olarak kaldı.

INT8 derlemesi ve üç karelik x86 emülasyonu tamamlandı. Ancak kartta denediğimiz üç yapılandırmada da C7x ilk çıkarımda yanıt vermedi. Bu nedenle YOLOv8n için hızlanma ölçemedik. Teslim sürümünde üç model de CPU üzerinde çalışıyor.

## Optik model neden gerekli? Baseline ve ablasyon

**Kısaca:**

- Etiket, her 1 saniyelik penceredeki paket teslim oranından (PDR) üretilir: PDR > %80 SAĞLIKLI, %30–80 BOZULMUŞ, < %30 KOPUK.
- **PDR ve paket sayıları model girdisinde yoktur.** Model kanal durumunu yalnızca fotodiyot sinyalinin fiziksel istatistiklerinden ve ortam ışığından kestirir.
- Canlı sistemde paket sayacı ek bir denetim olarak kullanılır.
- Kanal seçimi ve güvenli iniş, modelin çıktısını kullanan **deterministik bir durum makinesiyle** yönetilir.

### Algoritmik yaklaşım ve fiziksel gerekçe

LED, 10 Hz'te paket taşıyan bir ışık darbesi dizisi üretir. Bağlantı sağlamken fotodiyot bu darbeleri görür ve sinyal belirgin biçimde dalgalanır.

- **`signal_std` ve `signal_amplitude`:** Modülasyonun gücünü ölçer.
- **`signal_mean`:** Ortam ışığının da içinde olduğu DC seviyesi.
- **`shape_ratio`:** Formülü `amplitude / (std + 1e-6)`. Dalga biçiminin şeklini ölçer: kısa ve seyrek sıçramalar (ör. lamba titremesi, kısmi engel) ile düzenli darbe dizisini ayırt eder.
- **`coefficient_of_variation`:** Formülü `std / (|mean| + 1e-6)`. Modülasyonu DC seviyesine göre normalleştirir; ortam ışığı arttıkça aynı std'nin anlamı değişir.
- **`saturation_flag`:** Formülü `saturation_ratio > 0`. ADC doygunluğunu işaretler.

Formüller `training/optik/egit_optik.py` ve kartta çalışan `src/optik_tahmin.py` içinde aynıdır. Model, RandomForest'tır (50 ağaç, derinlik ≤ 8). Bilinen bir yöntemdir; özgünlük iddiası mimaride değil, fiziksel veri üretimi, özellik mühendisliği ve sistem entegrasyonundadır.

### Değerlendirme protokolü (LOSO)

- 10 kayıt oturumunun her biri bir kez test oturumu olur. Bütün yöntemler aynı 10 fold'da değerlendirilir.
- Ölçekleme, eşik araması ve hiperparametre seçimi yalnızca eğitim fold'unda yapılır.
- Hiperparametreler, eğitim oturumları üzerinde iç LOSO ile seçilir.
- PDR, paket sayıları, oturum ve deney ailesi bilgisi girdiye girmez.
- Raporlanan değerler, 10 fold'un tahminleri birleştirilerek (pooled out-of-fold) hesaplanır.
- **Sınıf eksikliği:**
  - `light` (15:56) oturumunda KOPUK sınıfı yoktur.
  - `partial` (16:31) oturumunda KOPUK sınıfı yoktur.
  - Fold bazlı macro-F1 bu oturumlarda yalnızca mevcut sınıflar üzerinden hesaplanır.
- **Sınırlama:** Teslim modelinin hiperparametreleri, önceki bir çalışmada tüm oturumlar görülerek seçilmiştir. Bu yüzden RF-8 satırı hafif iyimser olabilir. Diğer öğrenen yöntemler her fold'da iç CV ile ayarlandı.

Betik: `training/optik/ablasyon_optik.py`. Sonuç tabloları `docs/ablasyon/` altında (CSV/JSON). Eğitim verisi repoda olmadığı için betikler `--veri` ile verilen kayıt dosyasıyla çalışır.

**Bu tablo, aşağıdaki "Sonuçlar" bölümündeki 414 örneklik teslim test seti sonucundan ayrı bir protokoldür.**

| Yöntem (LOSO, 2575 örnek) | Macro-F1 | Doğruluk | Dengeli doğruluk | KOPUK→SAĞLIKLI | KOPUK→BOZULMUŞ | Fold ort. ± std |
|---|---|---|---|---|---|---|
| Çoğunluk sınıfı | 0,157 | 0,217 | 0,172 | 0,740 | 0,000 | 0,096 ± 0,073 |
| Eşik: genlik | 0,590 | 0,637 | 0,590 | 0,031 | 0,360 | 0,492 ± 0,197 |
| Lojistik regresyon (8 özellik) | 0,799 | 0,842 | 0,816 | 0,012 | 0,057 | 0,688 ± 0,179 |
| RF, yalnız 5 ham özellik | 0,800 | 0,842 | 0,815 | 0,014 | 0,088 | 0,678 ± 0,172 |
| Karar ağacı (8 özellik) | 0,813 | 0,854 | 0,829 | 0,001 | 0,082 | 0,707 ± 0,122 |
| Karar ağacı, genlik + std (2 özellik) | 0,832 | 0,869 | 0,851 | 0,002 | 0,079 | 0,702 ± 0,177 |
| **Eşik: standart sapma** | **0,855** | 0,897 | 0,856 | 0,002 | 0,067 | 0,704 ± 0,172 |
| **RF, 8 özellik (teslim modeli)** | **0,869** | 0,901 | 0,884 | 0,001 | 0,070 | 0,740 ± 0,169 |

SAĞLIKLI→KOPUK hatası, çoğunluk sınıfı ve genlik eşiği dışında bütün yöntemlerde 0'dır.

![Baseline karşılaştırması](docs/ablasyon/baseline_macro_f1.png)

| Sınıf bazlı F1 (LOSO) | SAĞLIKLI | BOZULMUŞ | KOPUK |
|---|---|---|---|
| Eşik: standart sapma | 0,928 | 0,689 (recall 0,698) | 0,948 |
| RF, 5 ham özellik | 0,860 | 0,602 (recall 0,712) | 0,936 |
| RF, 8 özellik | 0,926 | 0,729 (recall 0,820) | 0,952 |

### Özellik ablasyonu

Bütün satırlarda aynı RF hiperparametreleri kullanıldı.

- Türetilmiş özellikler macro-F1'i **0,800'den 0,869'a** çıkarır.
  - Fark +0,069. Oturum düzeyinde bootstrap %95 güven aralığı [+0,019, +0,120]; RF-8, 10 oturumun 8'inde daha iyi.
  - Katkının neredeyse tamamı `shape_ratio` (+0,039) ve `coefficient_of_variation` (+0,036) özelliklerinden gelir.
  - `saturation_flag` tek başına etkisizdir (+0,001).
- `ambient_lux` çıkarıldığında macro-F1 0,869’dan 0,864’e düşüyor. Farkın güven aralığı sıfırı içeriyor. Bu sonuç, yeni aydınlatma koşullarında performansın korunacağını göstermiyor.

![Özellik katkısı](docs/ablasyon/ozellik_katkisi.png)

### Araştırma sorularına cevaplar

1. **RF basit fiziksel eşiklerden daha mı başarılı?**
   - Genlik eşiğinden çok daha başarılı (+0,28).
   - **Tek bir std eşiğine göre fark küçük ve istatistiksel olarak belirsiz:** +0,014, bootstrap %95 güven aralığı [−0,029, +0,053]. RF 10 oturumun 8'inde daha iyi.
   - Bunu açıkça kabul ediyoruz: optik bağlantının durumu büyük ölçüde tek bir fiziksel büyüklükle, sinyal dalgalanmasıyla açıklanıyor.
2. **Türetilmiş özellikler performansı artırıyor mu?** Evet. RF için +0,069 macro-F1 ve güven aralığı sıfırı içermiyor.
3. **Önerilen modelin en büyük avantajı hangi sınıfta?** BOZULMUŞ sınıfında. F1 0,689'dan 0,729'a, recall 0,698'den 0,820'ye çıkıyor. SAĞLIKLI ve KOPUK'ta eşikle neredeyse aynı.
4. **Basit bir karar ağacı yeterli olur muydu?** Bu veride hayır. İç CV ile ayarlanmış 8 özellikli karar ağacı 0,813'te kaldı; std eşiğinin ve RF'in gerisinde (RF − ağaç: +0,057, aralık [+0,041, +0,076]).
5. **Model karmaşıklığı faydayla orantılı mı?**
   - Kazanç ılımlı. Maliyet de düşük: model 0,3 MB, kartta tek rapor < 1 ms, veri ise 1 Hz geliyor.
   - Esas kazanç BOZULMUŞ durumunun daha iyi yakalanması. Bu durum, sürü kuralında optiğin "zayıf ama kullanılabilir" olduğunu bildirir.
   - Daha sade bir alternatif (std eşiği) yakın sonuç veriyor. Bunu yedek/doğrulama yöntemi olarak görüyoruz.
6. **Performans oturumlar arasında kararlı mı?**
   - Hayır, tamamen değil. Fold macro-F1 değeri 0,48–0,96 arasında değişiyor (ortalama 0,740 ± 0,169).
   - Mesafe, açı ve karışık oturumlarda 0,81–0,96.
   - Ortam ışığı, kısmi engel ve engel oturumlarında 0,48–0,78. Bu oturumların ikisinde KOPUK sınıfı hiç yok; BOZULMUŞ ile SAĞLIKLI ayrımı da en zor koşul bu oturumlarda.

![Oturum bazında sonuç](docs/ablasyon/oturum_bazinda.png)

## Model ve paket sayacı ilişkisi

**Jürinin olası sorusu:** "Alıcı paket sayısını zaten ölçüyorsa model neden gerekli?"

**Önce dürüst bir not:** Etiket aynı 1 s penceresinin PDR değerinden üretildiği için, gecikmesiz ve 1 s pencereli bir paket sayacı etiketi tanım gereği **%100** verir. Bu bir model başarısı değildir. Bu yüzden karşılaştırmayı, sayacın gerçekte karşılaşabileceği koşullar altında yaptık:

- Canlı sistemde sayaç 2 rapor (≈ 2 s) üzerinden değerlendirilir.
- Bilgi gecikebilir ya da kaybolabilir.
- Bağlantı kurulurken sayacın henüz geçmişi yoktur.

**Yöntem:**

- Betik: `training/optik/zamansal_analiz.py`.
- Model tahminleri LOSO out-of-fold tahminleridir; her oturum kendi modeli tarafından görülmemiştir.
- Kayıt araları (>1,5 s) ile 75 kesintisiz koşu ayrıldı. Oturum ve koşu sınırları aşılmadı. Her karar yalnızca geçmiş bilgiyle verildi.
- Pencere başına paket sayısı `round(PDR / 10)` olarak alındı. Verici 10 Hz'te çalışıyor; TX sayacı deneyde ölçülmedi, tahmin edildi.
- Güncel hibrit kural, canlı uygulamadaki `RxDenetci` sınıfının kendisidir. Önceki kural (v3) karşılaştırma için betikte ayrıca tutuluyor.
- **Gecikme ve kayıp senaryoları simülasyondur.**

| Koşul | Yöntem | Macro-F1 | KOPUK iken "kullanılabilir" | Kullanılabilirken KOPUK (gereksiz kapatma) | İlk 3 s doğruluk |
|---|---|---|---|---|---|
| ideal (gecikmesiz, kayıpsız) | Yalnız model | 0,8691 | 0,0712 | 0,0169 | 0,8578 |
|  | Yalnız sayaç (2 s) | 0,9181 | 0,0146 | 0,0751 | 0,6178 |
|  | Güncel hibrit | 0,8881 | 0,0219 | 0,0216 | 0,8711 |
|  | Önceki hibrit (v3) | 0,8326 | 0,1834 | 0,0014 | 0,8489 |
| sayaç 1 s gecikmeli | Yalnız model | 0,8691 | 0,0712 | 0,0169 | 0,8578 |
|  | Yalnız sayaç (2 s) | 0,8596 | 0,0301 | 0,1143 | 0,4667 |
|  | Güncel hibrit | 0,8667 | 0,0420 | 0,0352 | 0,8578 |
|  | Önceki hibrit (v3) | 0,8280 | 0,1834 | 0,0068 | 0,8578 |
| sayaç 2 s gecikmeli | Yalnız model | 0,8691 | 0,0712 | 0,0169 | 0,8578 |
|  | Yalnız sayaç (2 s) | 0,8431 | 0,0255 | 0,1386 | 0,4667 |
|  | Güncel hibrit | 0,8709 | 0,0383 | 0,0318 | 0,8578 |
|  | Önceki hibrit (v3) | 0,8333 | 0,1724 | 0,0061 | 0,8578 |
| sayaç 3 s gecikmeli | Yalnız model | 0,8691 | 0,0712 | 0,0169 | 0,8578 |
|  | Yalnız sayaç (2 s) | 0,8231 | 0,0274 | 0,1684 | 0,4667 |
|  | Güncel hibrit | 0,8663 | 0,0429 | 0,0352 | 0,8578 |
|  | Önceki hibrit (v3) | 0,8343 | 0,1688 | 0,0068 | 0,8578 |
| sayaç %10 kayıp (ort. 5 s patlama) | Yalnız model | 0,8691 | 0,0712 | 0,0169 | 0,8578 |
|  | Yalnız sayaç (2 s) | 0,9001 | 0,0191 | 0,0843 | 0,6056 |
|  | Güncel hibrit | 0,8852 | 0,0292 | 0,0209 | 0,8709 |
|  | Önceki hibrit (v3) | 0,8352 | 0,1742 | 0,0030 | 0,8498 |
| sayaç %30 kayıp (ort. 5 s patlama) | Yalnız model | 0,8691 | 0,0712 | 0,0169 | 0,8578 |
|  | Yalnız sayaç (2 s) | 0,8505 | 0,0323 | 0,1137 | 0,5809 |
|  | Güncel hibrit | 0,8785 | 0,0486 | 0,0181 | 0,8678 |
|  | Önceki hibrit (v3) | 0,8376 | 0,1641 | 0,0053 | 0,8511 |

Kayıp senaryolarında tablo 20 tekrarın ortalamasını gösterir. [Ayrıntılı sonuçlar](docs/ablasyon/zamansal_sonuclar.csv)

**Bulgular:**

- **Sayaç anlık ve kesintisizken sayaç modelden iyidir.** Bu beklenen bir sonuç; etiket de aynı paketlerden üretiliyor.
- **Modelin ölçülmüş avantajları:**
  - Bağlantının ilk 3 saniyesinde karar verebiliyor (doğruluk 0,86; sayaçta 0,47–0,62).
  - Sayaç gecikmesinden ve kaybından etkilenmiyor.
  - Gereksiz kanal kapatma oranı düşük: 0,017. Sayaçta bu oran 2 s gecikmede 0,139'a çıkıyor.
- **Kopma algılamada sayaç modelden iyidir.** Kullanılabilirden KOPUK'a geçen 49 olayın 26'sını model, gerçek durum yeniden değişmeden önce yakalayamadı; sayaç (ideal) 10'unu kaçırdı. Güncel hibrit kural 11'ini kaçırıyor (önceki kural 33'ünü kaçırıyordu). 49 olayın 30'u yalnızca 1–2 saniye sürüyor.
- **Modelin erken uyarı sağladığına dair bir kanıtımız yok.** Böyle bir iddiada bulunmuyoruz.
- **Bu analizle canlı kuraldaki iki hata bulundu ve düzeltildi:**
  - Önceki kural, model KOPUK dediğinde 2 s içinde 2 paket gelmesini yeterli sayıp kararı BOZULMUŞ'a çeviriyordu. Bu PDR ≈ %10 demek; etiketin KOPUK sınırı ise %30. Ayrıca model SAĞLIKLI dediğinde kararı yalnızca hiç paket gelmezse düzeltiyordu; 2 s'de 1–5 paket gelirken (ör. oda ışığı modeli yanıltırken) SAĞLIKLI kalıyordu. Sonuç olarak KOPUK pencerelerin %18'i "kullanılabilir" sayılıyordu.
  - Güncel kural iki yönlüdür: sayaç etkinken 2 s'de 6'dan az paket gelirse karar KOPUK, en az 6 paket gelirse kullanılabilir olur. Yani "kullanılabilir mi" kararını sayaç, SAĞLIKLI/BOZULMUŞ ayrımını model verir. Bu oran %2,2'ye indi.
  - Başlangıçta sayaç hiç artmasa bile üçüncü geçerli okumada denetim devreye girer. Paket gelmezse 1 Hz rapor hızında ilk okumadan yaklaşık 2 saniye sonra KOPUK kararı çıkar. 3B ekran ayrıca son üç raporda en az iki kopma veya veri yok kaydı arar. Bu ek filtre aşağıdaki karşılaştırmaya dahil değildir.
  - Güncel kuralın davranışı birim testlerle doğrulandı. 6 paket sınırının gerçek düzenekteki davranışı ayrıca kontrol edilmelidir.

- **Altı koşulun ikisinde hibrit yöntem en yüksek macro-F1 değerini aldı.** Bunlar 2 saniye gecikme (0,8709) ve %30 sayaç kaybı (0,8785) senaryolarıdır. 1 ve 3 saniye gecikmede yalnız model, ideal koşulda ve %10 kayıpta yalnız sayaç öndedir. Bu sıralama gözlenen puanlara dayanır.
- İdeal koşulda hibrit yöntem 49 kopmanın 11’ini ve 51 geri dönüşün 18’ini kaçırdı. Önceki kuralda bu sayılar sırasıyla 33 ve 0 idi. Kopmaları daha iyi yakalayan yeni kural bazı geri dönüşleri kaçırıyor.

Kısacası, model ile sayaç birbirinin yerine geçmiyor; birbirini tamamlıyor. Model fiziksel kanalı anında ve sayaçtan bağımsız ölçüyor. Sayaç ise paketler aktığı sürece kesin bir doğrulama sağlıyor.

## Canlı bağlantı kararı

Optik modelin tahmini, alıcıdaki paket sayacıyla kontrol edilir. [Denetim kuralları](src/README.md) yalnızca canlı çalışmada uygulanır. Sayaç alanı gelen ilk 3 rapordan sonra denetim her zaman etkindir. Bundan sonra 2 s'de 6'dan az paket gelirse (sayaç hiç artmıyorsa da) karar KOPUK olur; en az 6 paket gelirse kullanılabilir sayılır ve SAĞLIKLI/BOZULMUŞ ayrımını model yapar. Alıcı sayaç alanı göndermiyorsa model tahmini tek başına geçerlidir. Özellikle oda ışığı altında zayıf LED sinyalinde kararlar dalgalanabilir.

### Kanal seçimi ve güvenli iniş

![RF, optik ve güvenli mod arasındaki beş geçiş ve süre eşikleri](docs/kararlar.png)

Canlı modda tek fiziksel optik bağlantının sonucu tüm takipçilerin simüle edilen optik kanalını besler. Tarayıcı, son iki saniyede ulaşan optik işaret paketlerinin oranını hesaplar. %80 eşiği bu simülasyon penceresine aittir. Eğitim etiketleri ise bir saniyelik fiziksel ölçümlerden gelir.

Geçiş koşulu sağlanmadığında takipçi mevcut durumunu korur. Durum değiştiğinde sayaçlar sıfırlanır. Güvenli modda takipçi önce bekler, ardından uygun bir iniş noktasına yönelir. Bağlantı yere temas etmeden geri döner ve dönüş koşulu sağlanırsa iniş iptal edilir.

## Sonuçlar

**Teslim test seti protokolü:** eğitimde hiç kullanılmayan 2 oturum, 414 optik örnek. Bu protokol, yukarıdaki 10 oturumluk LOSO karşılaştırmasından ayrıdır; iki protokolün sayıları birbiriyle karıştırılmamalıdır.

Sonuçlar `src/degerlendir.py` ile `test-seti/` üzerinde elde edildi (`sonuc.json`). Optik skorlar, paket denetiminden önceki model tahminlerine aittir. Tablodaki canlı gecikmeler yaklaşık gözlemlerdir; ayrıntılı ölçüm kapsamları aşağıdaki "Gerçek zamanlı performans" başlığındadır.


| | Değer |
|---|---|
| **Optik macro-F1 (ana metrik)** | **0,8976** |
| Optik doğruluk / dengeli doğruluk | 0,9179 / 0,9197 |
| Optik: KOPUK'u SAĞLIKLI sanma oranı | 0,0 (108 KOPUK örneğin hiçbiri) |
| RF macro-F1 / doğruluk | 0,9701 / 0,9912 |
| İHA mAP@0.5 | 0,6463 |
| İHA precision / recall (güven 0,2) | 0,818 / 0,604 |
| FPS | Optik: veri 1 Hz gelir, model kısıtı değildir. İHA: değerlendirmede 0,91 kare/s uçtan uca, canlıda ~0,8 kare/s (kartta, CPU) |
| Canlı uygulamada yaklaşık gecikme (ms) | Kartta, canlı sunucuda ölçülen: optik < 1 ms; RF ~1,6 ms; İHA ~1100–1350 ms (ön işleme + çıkarım + NMS) |

### Optik modelin hata analizi

![Optik modelin karışıklık matrisi. Satırlar gerçek sınıfı, sütunlar tahmini gösterir.](docs/optik_matris.png)

<details>
<summary>Örnek sayılarını tablo olarak göster</summary>

| | SAĞLIKLI | BOZULMUŞ | KOPUK |
|---|---|---|---|
| SAĞLIKLI | 213 | 24 | 0 |
| BOZULMUŞ | 5 | 60 | 4 |
| KOPUK | 0 | 1 | 107 |

</details>

34 hatanın 24’ünde model sağlıklı bir bağlantıyı bozulmuş olarak sınıflandırdı. Kopuk 108 örneğin 107’sini doğru tanıdı, birini bozulmuş olarak işaretledi. Bu sonuçlar mesafe ve kısmi engel oturumlarına aittir.

### Gerçek zamanlı performans

`degerlendir.sh` her çalıştırıldığında aşağıdaki süreleri ölçer ve `sonuc.json` içine yazar. Ölçümler, çalıştırıldığı makinenin CPU'sundaki değerlerdir. Isınma çalıştırmaları ölçüme katılmaz.

| Alan (`sonuc.json`) | Kapsam |
|---|---|
| `gecikme_ort_ms`, `gecikme_p95_ms`, `ek_metrikler.optik_gecikme_medyan_ms` | Optik: tek rapor için özellik çıkarımı + ONNX çıkarımı (5 ısınma) |
| `rf_gecikme_ort_ms`, `rf_gecikme_medyan_ms`, `rf_gecikme_p95_ms` | RF: tek satır ONNX çıkarımı, 500 karar (önce bir toplu çağrı) |
| `iha_gecikme_ort_ms`, `iha_gecikme_medyan_ms`, `iha_gecikme_p95_ms`, `iha_fps` | İHA: yalnız model çıkarımı (3 ısınma) |
| `iha_on_isleme_ort_ms` | İHA: JPEG çözme + letterbox |
| `iha_son_isleme_ort_ms` | İHA: güven eşiği 0,2 + kutu dönüşümü + NMS 0,5 (canlıdaki son işleme) |
| `iha_uctan_uca_ort_ms`, `iha_uctan_uca_p95_ms`, `iha_fps_uctan_uca` | İHA: ön işleme + çıkarım + son işleme |

**T3-GEM-O1 üzerinde ölçülen değerler.** 19 Aralık 2026'da `degerlendir.sh` ile ölçüldü. Ölçümün tamamı ARM Cortex-A53 CPU'da yapıldı (onnxruntime `CPUExecutionProvider`); hızlandırıcı kullanılmadı.

| Model | Kapsam | Ortalama | Medyan | p95 | FPS |
|---|---|---|---|---|---|
| Optik (414 rapor) | özellik çıkarımı + çıkarım | 0,67 ms | 0,64 ms | 0,80 ms | — (veri 1 Hz) |
| RF (500 karar) | tek satır çıkarım | 0,61 ms | 0,60 ms | 0,75 ms | — |
| İHA (288 kare) | yalnız çıkarım | 1077,8 ms | 1079,5 ms | 1095,3 ms | 0,93 |
| İHA | ön işleme (JPEG + letterbox) | 22,5 ms | | | |
| İHA | son işleme (eşik + NMS) | 1,2 ms | | | |
| İHA | uçtan uca | 1101,4 ms | | 1118,8 ms | 0,91 |

- İHA tespitinde sürenin yaklaşık %98'i model çıkarımına gidiyor; ön işleme ve son işleme ihmal edilebilir düzeyde.
- Canlı uygulamada gözlenen ~1100–1350 ms'lik süreye HTTP aktarımı ve kare çözme de dahildir.
- Optik veri 1 Hz geldiği için optik modelde FPS anlamlı bir kısıt değildir: tek bir rapor 1 ms'nin altında işleniyor.
- Doğruluk metrikleri kartta da bilgisayardakiyle aynı çıktı (optik macro-F1 0,8976, İHA mAP@0.5 0,6463).

## Demo videosu

**GEM-SWARM canlı demosu (85 s, tek çekim):** https://www.youtube.com/watch?v=wzcHg3OPOaI

Videoda sırasıyla şunlar görülür:

- T3-GEM-O1 monitöründe her saniye akan optik kararlar (`rx +20`: 2 s'de 20 paket).
- Fiziksel LED–fotodiyot düzeneği ve STM32 kartları.
- 3B dünyadaki "Gemstone'da çalışan modeller" paneli: optik kanal, RF bağlantısı ve YOLO kartta çalışıyor.
- RF karıştırıcı açılınca takipçiler optik kanala geçer ("RF yetersiz, optik uygun").
- LED elle kapatılınca kart KOPUK kararı verir, iki kanal da gittiği için takipçiler güvenli inişe geçer.
- LED açılınca optik geri gelir ve iniş iptal edilir, takipçiler yeniden kalkar.

Ekip dışı İHA tespiti videoda ayrıca canlandırılmadı. YOLOv8n'in kartta çalıştığı, videodaki "Gemstone'da çalışan modeller" panelinin YOLO satırında görülür (≈1,3 s/kare). Test sonuçları ve örnek tespitler yukarıdaki "İHA tespiti (YOLOv8n)" bölümündedir.

## Bu yarışmadaki katkı

Takım, LED ve fotodiyotla kurduğu bağlantıda 10 oturum boyunca 2.575 ölçüm kaydetti. Paket teslim oranından üretilen etiketlerle optik kanal modelini eğitti. Gemstone O1 üzerindeki üç modelin sonuçlarını tarayıcıdaki sürü simülasyonuna bağladı. Böylece fiziksel bağlantıdaki bir kesintinin simüle edilen uçuş kararlarına etkisi canlı izlenebilir.

### Özgün değer

- **Ölçüm ve etiketleme.** Paket teslim oranı eğitim etiketini belirler. Optik model bu oranı girdi olarak almadan fotodiyot ve ortam ışığı özelliklerinden kanal durumunu tahmin eder.
- **Canlı doğrulama.** STM32 paket sayacı, model tahminini çalışma sırasında denetler. Böylece ortam ışığının güçlü olduğu bir durumda paket akışının kesilmesi de karara yansıyabilir.
- **Kapsam.** Kullanılan model mimarileri (RandomForest, YOLOv8n) bilinen yöntemlerdir. Özgün katkı fiziksel veri üretimi, özellik mühendisliği (katkısı ablasyonla ölçüldü), sistem entegrasyonu ve deneysel doğrulamadadır.
- **Fiziksel deney ve simülasyon.** Aynı düzeneği kullanarak RF koşullarını tarayıcıda değiştirip gerçek optik kesintilerin takipçilerin davranışına etkisini gözlemleyebiliyoruz.

## Sınırlamalar ve gelecek çalışmalar

| Mevcut sınır | Sonraki deney |
|---|---|
| Tek masaüstü optik bağlantısı tüm takipçileri temsil ediyor. | Her takipçi için ayrı alıcıyla mesafe, açı ve gün ışığı etkisini ölçmek. |
| Optik hiperparametre araması test oturumlarını da kapsadı. | Yeni oturumlarda ham model ve sayaç destekli kararları ayrı değerlendirmek. |
| RF verileri ve kamera görüntüleri simülasyondan geliyor. Gerçek uçuş performansı henüz ölçülmedi. | Gerçek telemetri ve kamera kayıtlarıyla doğrulama yapmak, ardından kontrollü uçuş denemelerine geçmek. |
| YOLOv8n kartın CPU’sunda yaklaşık 0,8 kare/s işliyor. | C7x üzerinde takılmaya neden olan işlemi alt ağ testleriyle araştırmak ve çalışan sürümde gecikme ile mAP değerlerini karşılaştırmak. |
| Tek bir std eşiği RF'e yakın (LOSO macro-F1 0,855 / 0,869; fark istatistiksel olarak belirsiz). RF'in kazancı BOZULMUŞ sınıfında. | Yeni oturumlarda eşik ve RF'i önceden belirlenmiş bir protokolle karşılaştırmak. |
| Oturumlar arası başarı değişken (fold macro-F1 0,48–0,96); ortam ışığı ve kısmi engel en zor koşullar. | Bu koşullarda daha fazla kayıt almak. |
| TX sayacı ölçülmedi (10 Hz varsayımı); sayaç gecikme ve kayıp senaryoları simülasyon. | Canlı kayıtlarda ham rx/tx sayaçlarını saklayıp gerçek gecikmeyle değerlendirmek. |
| Sayaç denetimi son üç geçerli sayaç okumasının ilk ve son değerlerini karşılaştırır. Raporlar 1 Hz hızında kesintisiz gelirse iki aralık 2 saniye sürer ve 10 Hz vericide 6 paket %30 PDR’ye karşılık gelir. Sayaç alanı eksikse o raporda yalnız model karar verir. Önceki okumalar saklandığı için sayaç geri geldiğinde pencere 2 saniyeyi aşabilir. Sabit 6 paket eşiği bu durumda düşük teslim oranını olduğundan iyi gösterebilir. | Pencere süresini zaman damgalarıyla ölçmek ve kesintilerden sonra eşiği doğrulamak. |
| Canlı denetimin "paket akıyor" sınırı etiketle uyumlu hâle getirildi (2 s'de 6 paket = PDR %30). Etki yalnızca simülasyonda ölçüldü. | Sınırı gerçek düzenekte farklı mesafe ve ışık koşullarında doğrulamak. |

## Kullanılan yapay zekâ araçları

ChatGPT (OpenAI) deney planlama, optik özellik seçimi, model değerlendirme ve dokümantasyon çalışmalarında kullanıldı.

Claude (Anthropic): 3B sürü simülasyonu, RF kanal simülasyonu, İHA tespit veri üreticisi, kart üzerindeki çıkarım sunucusu, değerlendirme betikleri ve dokümantasyon yazımında kod asistanı olarak kullanıldı.

## Takım ve lisans

- **Takım:** GÖKTÜRK AI
- **Takım Kaptanı:** BurakA2
- **Üyeler:** [BurakA2](https://github.com/BurakA2), [rftbrkzkn](https://github.com/rftbrkzkn)
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - YOLOv8n ön-eğitimli ağırlıklar ve Ultralytics (eğitim için): AGPL-3.0
  - three.js, OrbitControls, Sky, Line2 (3B dünya, `src/3b_dunya/vendor/`): MIT
  - Sora ve JetBrains Mono yazı tipleri (`src/3b_dunya/vendor/fonts.css`): SIL Open Font License 1.1
  - onnxruntime: MIT · numpy: BSD-3-Clause · Pillow: MIT-CMU (HPND)
  - pyftdi: BSD-3-Clause · pyusb: BSD-3-Clause · pyserial: BSD-3-Clause
  - scikit-learn: BSD-3-Clause · skl2onnx: Apache-2.0 · pandas: BSD-3-Clause (eğitim için)
  - Veri setleri: hepsi takım tarafından üretildi (optik düzenek kayıtları, RF ve 3B dünya simülasyonları).
