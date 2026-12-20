# EchoEdge — Birleşik Ses + IMU Enkaz Dinleme Düğümü (T3-GEM-O1)

T3 Gemstone O1 üzerinde çalışan; USB mikrofon ile kart üstü ICM-20948 IMU sensörünü iki bağımsız kanal olarak dinleyen, çıkarımın tamamını TI AM67A C7x/MMA yapay zekâ hızlandırıcısında gerçekleştiren ve çıktıları çift aşamalı karar katmanında birleştiren, internetsiz bir enkaz dinleme düğümüdür.

## Problem ve kullanım senaryosu

Deprem ve enkaz arama-kurtarma çalışmalarında yalnızca sese dayalı dinleme jeneratör, iş makinesi ve rüzgâr gürültüsünde zorlanır; yalnızca titreşime dayalı dinleme ise ses verebilen ancak vuramayan bir kazazedeyi kaçırır. Afet bölgesinde şebeke ve internet erişimi bulunmadığından çıkarımın uzak sunucu yerine doğrudan uç cihazda, düşük gecikmeyle ve çevrimdışı yapılması gerekir.

Projenin odağı, iki farklı sensör modalitesini tek bir T3-GEM-O1 kartında işleyip birleştiren **uç yapay zekâ ve karar algoritmasıdır**; çevre birimleri (USB mikrofon ve kart üstü IMU) yalnızca algoritmaya gerçek zamanlı veri sağlamak için kullanılır:

1. **Ses kanalı — Saf V2 (`16 kHz` mikrofon, 8 sınıf):** 3 saniyelik pencereleri saf NumPy ön uçtan (`Log-Mel + PCEN + Delta`) geçirip `help_speech`, `weak_vocalization`, `groaning`, `screaming`, `crying`, `breathing`, `non_help_speech`, `environmental_noise` sınıflarına ayırır. Karar katmanı, 6 insan sınıfının toplamı ile en baskın insan/arka plan oranını birleştiren kalibre edilmiş `insan_skoru` değerini kullanır ve arka plan baskın gürültüyü bastırır.
2. **IMU kanalı (`225 Hz` ICM-20948, 2 sınıf):** 2 saniyelik 3 eksenli ivme pencerelerini `5 Hz` yüksek geçiren süzgeç, yönden bağımsız vektör büyüklüğü ve `Log-STFT + PCEN + Delta` ön ucu ile `arka_plan` / `darbe_vurus` olarak sınıflandırır.
3. **Eşzamanlı + Paralel Motor ([`src/es_zamanli_motor.py`](src/es_zamanli_motor.py)):** Mikrofon ve IMU akışlarından zaman damgalı kesitler (`snapshot_zamanli()`) alınır, iki sensör arasındaki zaman farkı (`Δt ms`) ölçülür ve Ses V2 ile IMU modelleri `ThreadPoolExecutor(max_workers=2)` ile paralel yürütülür.
4. **Çift Aşamalı Doğrulama ([`src/karar_fuzyon.py`](src/karar_fuzyon.py) → `CiftAsamaliDogrulayici`):** Açılış ortam kalibrasyonu (sessizlik kapısı), jiroskop hareket kapısı ve STA/LTA ritim doğrulayıcı sonrasında:
   - **Aşama 1A (Ses V2):** Kalibre edilmiş insan sesi skoru ve ardışık isabet.
   - **Aşama 1B (IMU Sismik):** Darbe olasılığı ve ritmik vuruş onayı.
   - **Aşama 2 (Birleşik Onay):** İki kanal eşzamanlı veya `6 sn` korelasyon tutma penceresi içinde birlikte onay verirse **Bayesyen olabilirlik oranı** ile birleşik güven hesaplanır ve `DOGRULANMIS_KAZAZEDE` (`KRITIK`) kararı üretilir.

### Klasör yapısı

| Yol | Açıklama |
|---|---|
| [`src/`](src/) | Kart üzerinde çalışan saf NumPy ön uçlar (`ses_onuc.py`, `imu_onuc.py`), TIDL/ONNX çıkarım motoru (`cikarim_motoru.py`), paralel motor (`es_zamanli_motor.py`), karar/füzyon (`karar_fuzyon.py`), donanım sürücüleri (`donanim.py`, `donanim_test.py`), değerlendirme (`degerlendir.py`) ve canlı izleme panelleri (`canli_panel.py`, `web_panel.py`) |
| [`model/`](model/) | ONNX modelleri, ön işleme yapılandırmaları ve TI AM67A C7x TIDL INT8 derlenmiş dosyalar ([`model/ses/`](model/ses/), [`model/imu/`](model/imu/)) |
| [`test-seti/`](test-seti/) | Jüri değerlendirmesi için 160 örnek (80 IMU `.npz`, 80 ses `.wav`) ve [`etiketler.csv`](test-seti/etiketler.csv) |
| [`training/`](training/) | IMU/ses veri hazırlama, eğitim (`train.py`, `model.py`) ve TIDL INT8 derleme betikleri (`compile_tidl_ses_v2.py`, `compile_tidl_imu.py`) |
| [`tests/`](tests/) | Birleşik akış, ön uç, karar katmanı ve panel birim testleri |
| [`degerlendir.sh`](degerlendir.sh) | `olcum/calistir.py` tarafından internetsiz çağrılan değerlendirme betiği |
| [`docs/`](docs/) | Mimari diyagram ([`docs/duzenek.png`](docs/duzenek.png)) |

## Donanım düzeneği

- **Ana kart:** T3 Gemstone O1 (TI AM67A, Cortex-A53 + C7x/MMA yapay zekâ hızlandırıcısı)
- **Ses girişi:** USB yaka mikrofonu (`JieLi Technology USB Audio`, ALSA `hw:1,0`, GStreamer ile `48 kHz` → `16 kHz` mono)
- **Titreşim sensörü:** Kart üzerindeki InvenSense ICM-20948 (`SPI /dev/spidev0.3`, Linux IIO veya I2C otomatik algılama; `225 Hz`, ±2 g ivmeölçer + ±250 dps jiroskop)

![Düzenek](docs/duzenek.png)

## Kurulum ve çalıştırma

Referans ortam: **T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04)** + **`t3-gem-o1-edgeai` 11.0** (`k3-am67a-t3-gem-o1-edgeai-apps.dtbo` etkin).

Kart üzerinde çalışan tüm `src/` modülleri yalnızca Python standart kütüphanesi, `numpy` ve `onnxruntime` kullanır; ek Python ya da sistem paketi gerekmez ([`requirements.txt`](requirements.txt) ve [`apt.txt`](apt.txt) bu nedenle boştur). Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır.

```bash
# 1) Şablon ve şartname kontrolü (repo kök dizininden)
python3 olcum/kontrol.py --takim echoedge

# 2) test-seti/ ile resmî jüri değerlendirmesi (repo kök dizininden; root ve internetsiz)
sudo python3 olcum/calistir.py --takim echoedge

# Takım klasörü içinden hızlı değerlendirme:
cd takimlar/echoedge
sudo bash -c "source /opt/t3-edgeai-env && bash degerlendir.sh"

# 3) Ortam, sensör ve C7x TIDL hızlandırıcı tanılaması (kart üzerinde)
sudo bash -c "source /opt/t3-edgeai-env && python3 src/donanim_test.py"

# 4) Canlı SSH terminal paneli (Çift Aşamalı Doğrulama TUI)
# Kısayollar: [q] çıkış, [r] .wav/.npz/CSV kayıt aç/kapa, [b] ortam kalibre (3 sn), [c] sıfırla
sudo bash -c "source /opt/t3-edgeai-env && python3 src/canli_panel.py"

# 5) Canlı Offline Web Paneli (harici paket/CDN yok; tarayıcıdan http://<kart-ip>:8080)
sudo bash -c "source /opt/t3-edgeai-env && python3 src/web_panel.py --port 8080"

# Sensör bağlı değilken eşzamanlı benzetim (isteğe bağlı --demo-motor ile onnxruntime olmadan):
python3 src/canli_panel.py --audio-backend simulate --imu-backend simulate --senaryo cift_dogrulama
python3 src/web_panel.py --audio-backend simulate --imu-backend simulate --port 8080
```

Hızlandırıcı (`TIDLExecutionProvider`) root yetkisi ve `/opt/t3-edgeai-env` ortam değişkenlerini ister (`olcum/calistir.py` bunları kendisi yükler). Yetki ya da derlenmiş dosyalar eksikse kod uyarı verip CPU'ya geçer; hangi yolun kullanıldığı `sonuc.json` içindeki `ses_tidl_aktif` ve `imu_tidl_aktif` alanlarında görünür.

## Model

- **Mimari:**
  - **Ses modeli:** ReLU'lu MobileNetV2 (`model/ses/gemstone_audio_v2.onnx`, giriş `(1, 3, 64, 301)`: Log-Mel + PCEN + Delta, `16 kHz`, 3 saniye; çıkış `(1, 8)`; 100 ONNX düğümü).
  - **IMU modeli:** `SeismicNetTiny` (`training/model.py`; 3 derinlemesine ayrılabilir blok + sabit `AvgPool2d(4)`; giriş `(1, 3, 32, 32)`: Log-STFT + PCEN + Delta, `225 Hz`, 2 saniye; çıkış `(1, 2)`; 10.658 parametre; 19 ONNX düğümü).
- **Model biçimi:** ONNX (opset 11) + TI AM67A TIDL INT8 derlenmiş dosyalar.
- **Model dosyaları:** [`model/ses/`](model/ses/) (`gemstone_audio_v2.onnx`, `config_v2.json`, `artifacts/`) ve [`model/imu/`](model/imu/) (`seismic_net.onnx`, `frontend_config.json`, `calibration_data.npy`, `tidl_artifacts/`). Tüm model dosyaları doğrudan repo içindedir; harici indirme gerekmez.
- **Görev türü:** Ses sınıflandırma (8 sınıf) + titreşim sınıflandırma (2 sınıf) + kural tabanlı çift aşamalı karar katmanı.
- **Başarım metriği ve gerekçesi:** **Makro F1 (`makro_f1`)**; iki kanalın makro F1 değerlerinin örnek sayısıyla ağırlıklı ortalaması. Enkaz dinleme probleminde arka plan uzun, yardım işareti nadirdir; basit doğruluk oranı çoğunluk sınıfını ödüllendirdiği için yanıltıcı olur. Sekiz ses sınıfı arasındaki ince ayrım (ör. inilti / zayıf ses) sahada ikincildir; temel soru "insan sesi var mı?" olduğundan `ek_metrikler` içinde ikili insan F1'i (`ses_ikili_insan_f1`), insan sesini yakalama oranı (`ses_insan_yakalama_orani`), yanlış alarm oranı (`ses_yanlis_alarm_orani`) ve eşleştirilmiş çift aşamalı F1 (`cift_asamali_f1`) ayrıca raporlanır. Gecikme (`gecikme_ort_ms`, `gecikme_p95_ms`) ve `fps` ikincil referanstır.
- **Eğitim verisi:**
  - **IMU kanalı:** Açık titreşim veri setlerinden üretilmiş 400 adet `225 Hz` üç eksenli klip (256 eğitim / 64 doğrulama / 80 test). `darbe_vurus`: Zenodo 6813857 alüminyum plaka darbe çekici kayıtları (CC BY 4.0). `arka_plan`: CWRU rulman/motor titreşim kayıtları. Bölümleme konuma ve çalışma koşuluna göre yapılmıştır.
  - **Ses kanalı:** Tamamı sentetik, `16 kHz` mono, 2–8 saniyelik 3.880 klip (2.716 eğitim / 584 doğrulama / 580 test; 40 sanal konuşmacı). Konuşma ve vokal sınıfları Türkçe metinden konuşma sentezi (Coqui Glow-TTS + HiFi-GAN Türkçe modeli, MBROLA tr1/tr2, espeak-ng) ve WORLD ses kodlayıcısıyla konuşmacı/stil dönüşümünden; ortam gürültüleri prosedürel sentezden üretilmiş, ardından enkaz akustik kanal benzetiminden geçirilmiştir. Bölümleme sanal konuşmacıya ve kaynağa göredir; eğitim, doğrulama ve test arasında ortak konuşmacı, ortak kaynak veya birebir aynı ses yoktur (dosya özetleriyle doğrulanmıştır). **Veri setinde gerçek insan sesi kaydı yoktur.**
- **Test verisi:** [`test-seti/`](test-seti/) içinde toplam 160 örnek: 80 IMU klibi (`.npz`, sınıf başına 40) ve 80 ses klibi (`.wav`, 8 sınıf, sınıf başına 10) ile [`etiketler.csv`](test-seti/etiketler.csv). Ses klipleri sentetik veri setinin 580 kliplik test bölümünden seçilmiştir; IMU klipleri eğitimde kullanılmayan konum ve çalışma koşullarındandır. TIDL INT8 kalibrasyonunda test verisi kullanılmamıştır.
- **Eğitim süreci:** IMU modeli `training/train.py` ile üç boyutlu döndürme, -10..+20 dB gürültü karıştırma, MEMS gürültüsü ve kazanç artırmalarıyla AdamW + kosinüs öğrenme oranı kullanılarak 40 epoch sıfırdan eğitilmiştir. Ses modeli (MobileNetV2, 8 sınıf) ayrı bir PyTorch eğitim ortamında 2.716 sentetik klip üzerinde ince ayar yapılarak eğitilmiş, model seçimi `config_v2.json` içindeki `0.5*macro_f1 + 0.25*recall(breathing) + 0.25*recall(weak_vocalization)` puanına göre yapılmıştır; sentetik veri üretimi, bölümleme ve TIDL derleme betikleri `training/` altındadır (`ses_sentetik_uret.py`, `ses_veriseti_birlestir.py`, `compile_tidl_ses_v2.py`).
- **Hızlandırıcıya derleme:** Her iki model de x86-64 Ubuntu üzerinde `edgeai-tidl-tools` `11_00_06_00` (AM67A) ve `TIDLCompilationProvider` ile INT8'e derlenmiştir (`training/compile_tidl_ses_v2.py`, `training/compile_tidl_imu.py`).
  - **Ses:** 96 kalibrasyon karesi, 5 yineleme (test seti dışından sentetik örnekler, `src/ses_onuc.py` ön ucuyla). Özellik haritasının tamamını kaplayan `AveragePool` (`2×10` çekirdek) düğümü, TIDL'nin kare olmayan çekirdeği iki alt grafiğe bölmesini önlemek için matematiksel olarak eşdeğer `GlobalAveragePool` ile değiştirilmiştir; ağırlıklar değişmemiş ve 96 örnekte FP32 çıktı farkı `0` ölçülmüştür.
  - **IMU:** 100 kalibrasyon karesi, 5 yineleme; dinamik `AdaptiveAvgPool2d` yerine sabit `AvgPool2d(4)`.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - **C7x/MMA hızlandırıcısında:** Ses MobileNetV2 `100 / 100` ONNX düğümü (tek alt grafik) ve IMU SeismicNetTiny `19 / 19` ONNX düğümü (tek alt grafik) — kartta `donanim_test.py` ve `calistir.py` ile doğrulanmıştır (`model/ses/artifacts/allowedNode.txt`, `model/imu/tidl_artifacts/allowedNode.txt`).
  - **CPU'da (Cortex-A53):** Saf NumPy sinyal ön işleme (süzgeç, STFT/Mel, PCEN, Delta) ve karar katmanı (sessizlik kapısı, jiroskop hareket kapısı, STA/LTA ritim doğrulayıcı, Bayesyen birleştirme kuralı).
- **Hazır model kullanıldıysa:** Ses omurgası `torchvision` MobileNetV2'dir (BSD-3-Clause); **ImageNet üzerinde önceden eğitilmiş ağırlıklardan başlatılıp ince ayar yapılmıştır** (evrişim süzgeçleri ImageNet ağırlıklarıyla ortanca `0,99` kosinüs benzerliği taşır). TIDL uyumu için `ReLU6` yerine `ReLU` kullanılmış, sınıflandırıcı 8 sınıfa göre yeniden kurulmuştur. IMU modeli (`SeismicNetTiny`) bu proje için tasarlanıp sıfırdan eğitilmiştir.

## Sonuçlar

### Resmî değerlendirme özeti (`olcum/calistir.py --takim echoedge`)

T3-GEM-O1 referans ortamında (root, internetsiz, her iki model C7x/MMA TIDL INT8) `test-seti/` üzerindeki 160 örnek (80 IMU + 80 ses) için `olcum/calistir.py` çıktısı (`durum: basarili`):

| Ölçüt | Değer |
|---|---|
| Başarım metriği (`makro_f1`) | **0,9179** |
| IMU makro F1 (`80` örnek) | 0,9500 |
| Ses makro F1 (`80` örnek, 8 sınıf) | 0,8859 |
| Ses ikili insan F1 (`ses_ikili_insan_f1`) | 0,8925 (yakalama: 0,9833 · yanlış alarm: 0,2500) |
| Çift aşamalı doğrulama F1 (`cift_asamali_f1`, 160 çift) | 0,7907 (kesinlik: 0,7391 · duyarlılık: 0,8500 · yanlış alarm: 0,1000) |
| FPS | **14,0** |
| Gecikme ortalama / p95 (ms) | **71,3 / 240,8** |
| Hızlandırıcı aktarımı (`ses_tidl_aktif` / `imu_tidl_aktif`) | `1` (`100/100` düğüm) / `1` (`19/19` düğüm) |

### Hızlandırıcı (C7x INT8) ve CPU (FP32) karşılaştırması

| Yapılandırma | Genel makro F1 | IMU makro F1 | Ses makro F1 | Ses ikili insan F1 | FPS | Ort. / p95 gecikme (ms) | Ses salt model (ms) | IMU salt model (ms) |
|---|---|---|---|---|---|---|---|---|
| Kart: ikisi CPU (FP32) | 0,9312 | 0,9750 | 0,8873 | 0,8925 | 4,4 | 225,7 / 743,7 | 287,9 | 1,38 |
| Kart: IMU C7x + ses CPU | 0,9186 | 0,9500 | 0,8873 | 0,8925 | 5,0 | 202,0 / 728,6 | 269,3 | 1,57 |
| Kart: ikisi C7x (INT8) | 0,9179 | 0,9500 | 0,8859 | 0,8925 | 14,0 | 71,3 / 240,8 | 14,7 | 1,60 |
| x86 emülasyonu: ses INT8 (yalnız doğruluk) | — | — | 0,8859 | 0,8925 | — | — | — | — |

Karşılaştırma ve ölçüm notları:

- **Hız kazanımı:** Ses MobileNetV2 salt model çıkarımı CPU'da `287,9 ms` iken C7x'te `14,7 ms`'ye inmiştir (**~19,6× hızlanma**). Uçtan uca ortalama gecikme `225,7 ms`'den `71,3 ms`'ye düşmüş, işlem hızı `4,4 FPS`'den `14,0 FPS`'ye (**~3,2×**) çıkmıştır.
- **IMU modelinde hızlandırıcı kazancı yoktur:** `SeismicNetTiny` yalnızca 10.658 parametreli (50 KB) küçük bir model olduğu için C7x çağrı maliyeti (`1,60 ms`) CPU süresinden (`1,38 ms`) kısa değildir; yine de tüm 19 düğüm C7x'e aktarılmıştır.
- **Test seti (`133,7 ms`) ile canlı akış (`~52,7–71,0 ms`) süre farkı:** `test-seti/ses/` içindeki 80 kaydın 62'si 3 saniyeden uzundur (`2–8 sn`, ortalama `4,55 sn`). `degerlendir.py`, uzun klipleri `1 sn` kaydırmayla (`window_hop_seconds: 1.0`, `mean_softmax`) birden fazla 3 saniyelik pencerede değerlendirdiği için klip başına ortalama `133,7 ms` (`~119 ms` CPU NumPy ön işleme + `14,7 ms` C7x çıkarım) ölçülür. Canlı akışta (`src/web_panel.py`, `src/donanim_test.py`) ise her adımda tek bir 3 saniyelik pencere işlendiği için tekil ses çıkarımı `~42–69 ms` (salt C7x `4,4–6,1 ms`), Ses + IMU paralel motor döngüsü ise `~52,7–71,0 ms` sürer.
- **Nicemleme (FP32 → INT8) etkisi:** Genel makro F1 farkı `-0,0133`'tür (`0,9312` → `0,9179`). Ses modelinde 80 örneğin 79'unda karar değişmemiş (`0,8873` → `0,8859`, ikili insan F1 `0,8925` ile aynı); IMU modelinde 80 örneğin 2'sinde karar değişmiştir (`0,9750` → `0,9500`).
- **Bellek doğrulaması:** İki model birlikte C7x üzerinde çalışıp kapandığında paylaşımlı bellekte (`DDR_SHARED_MEM`) 14 ayırma / 14 serbest bırakma (`6.021.524` bayt) görülmüştür; bellek sızıntısı yoktur.

### Sınıf bazlı F1 dökümü (Kart, C7x INT8 — `olcum/calistir.py`)

Ses tarafında sınıf başına 10 örnek bulunduğundan tek bir örnek sınıf F1'ini yaklaşık `0,05` etkiler:

| Kanal | Sınıf | F1 |
|---|---|---|
| IMU (`80` örnek) | `darbe_vurus` | 0,9512 |
| IMU (`80` örnek) | `arka_plan` | 0,9487 |
| Ses (`80` örnek) | `screaming` | 0,9524 |
| Ses (`80` örnek) | `crying` | 0,9524 |
| Ses (`80` örnek) | `breathing` | 0,9000 |
| Ses (`80` örnek) | `groaning` | 0,8889 |
| Ses (`80` örnek) | `non_help_speech` | 0,8889 |
| Ses (`80` örnek) | `help_speech` | 0,8696 |
| Ses (`80` örnek) | `weak_vocalization` | 0,8571 |
| Ses (`80` örnek) | `environmental_noise` | 0,7778 |

- **Çift aşamalı doğrulama notu:** Çift aşamalı doğrulama, ses kanalının tek başına `%25` (`0,25`) olan yanlış alarm oranını **`%10`'a (`0,10`) indirerek yanlış alarmları %60 azaltır**. `cift_asamali_f1 = 0,7907` değerinin tekil kanal F1'lerinden düşük görünmesinin nedeni, `CiftAsamaliDogrulayici`'nın her iki kanalın birlikte onayını ve IMU tarafında ritim doğrulayıcıyı (`verify_rhythm`) şart koşmasıdır (`test-seti/imu/` içindeki 40 pozitif darbe klibinin 35'i ritim eşiğinden geçmekte, kalan tekil darbe klipleri kasıtlı olarak Aşama-2 onayı üretmemektedir; duyarlılık `0,85`, kesinlik `0,7391`). Bu metrik gerçek eşzamanlı olaylardan değil, `test-seti/` içindeki bağımsız ses ve IMU örneklerinin dört kadranda (ses var/yok × vuruş var/yok) deterministik eşleştirilmesinden hesaplanır.
- **Ses yanlış alarm dökümü:** İnsan sesi olmayan 20 ses örneğinin 5'i insan sesi sayılmıştır (`0,25`); insan sesi içeren 60 örneğin 59'u yakalanmıştır (`0,9833`).

### Bilinen sınırlar

- **Ses modeli tümüyle sentetik veriyle eğitilmiştir; test seti de aynı üretim hattından gelir.** Modeli hiç görmediği gerçek kayıtlarda yokladığımızda (ESC-50'den 128 klip; yalnız yerel ölçüm, veri repoda değildir) insan kaynaklı seslerin 48'de 26'sını insan sesi saymış, insan kaynaklı olmayan 80 sesin 24'ünde yanlış alarm vermiştir. ESC-50 sınıfları eğitim sınıflarıyla birebir örtüşmese de bu sonuç gerçek ortam başarımının test setinin altında olduğunu gösterir.
- **IMU eğitim verisi kartın kendi sensöründen değildir.** Pozitif ve negatif sınıflar iki ayrı açık veri setinden gelir; model vuruş/arka plan ayrımının yanında veri seti farklarını da öğrenmiş olabilir.
- **IMU modelinin kart sensöründeki gerçek başarımı test setindekinden düşüktür.** Kart üstü ICM-20948 ile kaydedilen ve eğitimde kullanılmamış 13 kayıtta (her biri 20 sn; 6 vuruş, 7 arka plan; 240 pencere, CPU FP32 ölçümü) vuruş yakalama oranı `86/112` (`0,77`), arka plan yanlış alarm oranı `12/128` (`0,09`), vuruş F1 `0,82` ölçülmüştür. Zeminde uzaktan vuruş yakalanamamış (`0/18`), zeminde yürüme pencerelerinin `8/18`'i vuruş sayılmıştır.
- **Birleşik (ses + IMU) başarım gerçek eşzamanlı olaylarda ölçülmemiştir.** `cift_asamali_f1`, bağımsız test örneklerinin deterministik eşleştirilmesine dayanır.
- **Kart elle tutulduktan hemen sonra yanlış KRITIK alarm oluşabilir.** Kart yerinden oynatıldığında hareket kapısı alarmı engeller; ancak kapı açıldığında 3 sn ses ve 2 sn IMU tamponunda kalan tutma sarsıntısı iki kanalı tetikleyebilir. Kart sabitlendikten sonra birkaç saniye beklenmelidir.
- **Alarm `6 sn` korelasyon penceresi boyunca açık kalır.** İki kanal onay verdikten sonra sinyal kesilse de `KRITIK` durumu pencere bitene kadar sürer; tek kanal skorları bilerek düşük ölçeklenir.
- **Web paneli kimlik doğrulamasız çalışır** ve `0.0.0.0` dinler; yalnızca kapalı yerel/USB ağda kullanılmalıdır.
- **Sonraki adımlar:** Kartın mikrofonu ve IMU'su ile eşzamanlı gerçek kayıt toplayıp modelleri bu veriyle yeniden eğitmek ve birleştirme kuralını gerçek eşzamanlı olaylar üzerinde ölçmek.

## Demo videosu

- **YouTube bağlantısı:** https://www.youtube.com/watch?v=qk2wWp4-s1k
- **İçerik (01:26, kesintisiz tek çekim):** T3-GEM-O1 kartı, USB mikrofon ve kart üstü ICM-20948 düzeneğiyle internetsiz gerçek zamanlı çalışma — yalnızca ritmik vuruş (`00:35`), yalnızca yardım çağrısı (`00:43`), eşzamanlı çift doğrulama (`00:51`) ve arka planda hilti gürültüsü altında saha testi (`01:02`).
- **Gerçek ortam doğrulaması:** Çekim, `test-seti/` dosyaları kullanılmadan tamamen gerçek ortamda canlı insan sesi, kart üstü sensörden canlı darbe/vuruş ve harici hilti gürültüsüyle yapılmış; eğitim ve test verilerinin canlı başarıma avantaj sağlamadığı gösterilmiştir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir: karta özel saf NumPy ses ve IMU ön uçları, TIDL uyumlu `SeismicNetTiny` mimarisi, sessizlik ve jiroskop hareket kapıları, STA/LTA ritim doğrulayıcı, çift aşamalı Bayesyen karar katmanı, eşzamanlı paralel motor (`src/es_zamanli_motor.py`), sıfır-bağımlılıklı canlı SSH TUI (`src/canli_panel.py`) ve offline Web Paneli (`src/web_panel.py`) ile ses modelini tek alt grafik olarak C7x'e derleten `GlobalAveragePool` uyarlaması.

## Kullanılan yapay zekâ araçları

Kod geliştirme, saf NumPy sinyal işleme dönüşümü, TIDL derleme sorununun teşhisi, test otomasyonu ve dokümantasyonda yapay zekâ kodlama asistanlarından yararlanılmıştır.

## Takım ve lisans

- **Takım:** EchoEdge (`takimlar/echoedge`)
- **Takım Kaptanı:** [`MehmetDr`](https://github.com/MehmetDr)
- **Üyeler:** [`yusraaaa-T`](https://github.com/yusraaaa-T), [`Ilknrdalgic`](https://github.com/Ilknrdalgic), [`yasemin57`](https://github.com/yasemin57), [`trkreyyan`](https://github.com/trkreyyan)
- **Danışman:** Yok (isteğe bağlı)
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Kişisel veri ve KVKK:** Repodaki tüm ses örnekleri sentetiktir; gerçek kişiye ait ses kaydı veya ad-soyad gibi kişisel veri içermez. Demo videosundaki konuşma/ses yalnızca takım üyelerine ait olup KVKK kapsamında kendi açık rızalarıyla canlı test amacıyla kaydedilmiş ve paylaşılmıştır; üçüncü kişilere veya 18 yaş altı bireylere ait kişisel veri bulunmamaktadır.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

Aşağıdaki GPL-3.0 ve ticari olmayan (NC) lisanslı araç ve veri setleri teslim edilen MIT lisanslı çalışma zamanı koduna (`src/`) dahil değildir; yalnızca çevrimdışı sentetik veri üretiminde veya yerel yoklama ölçümlerinde kullanılmıştır.

| Bileşen | Kaynak | Lisans |
|---|---|---|
| Zenodo 6813857 darbe çekici verisi | zenodo.org/records/6813857 | CC BY 4.0 |
| CWRU Bearing NumPy | github.com/srigas/CWRU_Bearing_NumPy | Açık akademik araştırma verisi |
| Coqui TTS Türkçe modelleri (Glow-TTS + HiFi-GAN, Common Voice TR ile eğitilmiş) | github.com/coqui-ai/TTS | Model kaydında MIT |
| MBROLA tr1 / tr2 ses veritabanları | github.com/numediart/MBROLA-voices | Ses veritabanına özgü lisans (ticari olmayan kullanım) |
| espeak-ng | github.com/espeak-ng/espeak-ng | GPL-3.0 |
| WORLD ses kodlayıcısı (pyworld) / pyroomacoustics | github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder / github.com/LCAV/pyroomacoustics | BSD-3 / MIT |
| Torchvision MobileNetV2 omurgası ve ImageNet ön eğitimli ağırlıkları | pytorch.org/vision | Kod BSD-3-Clause; ağırlıklar ImageNet ile eğitilmiştir (araştırma amaçlı kullanım koşulları) |
| ESC-50 (yalnız yerel sıfır-atış yoklamasında; repoda yoktur) | github.com/karolpiczak/ESC-50 | CC BY-NC 3.0 |
| PyTorch / ONNX Runtime / NumPy | pytorch.org / onnxruntime.ai / numpy.org | BSD-3 / MIT / BSD-3 |
