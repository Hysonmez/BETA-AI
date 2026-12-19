# IndoorGuard AI

T3 Gemstone O1 kartı üzerinde, USB kameradan gelen görüntüyü tamamen çevrimdışı işleyerek koridordaki nesneleri tespit eden ve göreli çarpışma riskini uyarı seviyesine dönüştüren uçtan uca bir uç yapay zekâ çözümü.

## Problem ve kullanım senaryosu

İç mekânlarda hareket eden bir araç veya robot için en büyük risk, güzergâh üzerindeki sabit engellerdir (sandalye, masa, kutu). Bu projede sabit bir USB kamera koridoru izler; model karedeki 14 sınıfı nesneyi tespit eder, takipçi nesneleri kareler arasında eşler ve risk motoru yalnızca güzergâh poligonu içindeki engeller için dört seviyeli bir uyarı üretir: `clear` (yol açık), `obstacle` (yolda engel), `closing` (engel yaklaşıyor) ve `stop` (çarpışma süresi kritik). Engelin görüntüdeki boyutunun büyüme hızından göreli kapanma hızı ve temas süresi tahmini çıkarılır.

Çıkarımın tamamı T3 Gemstone O1 üzerinde yapılır; bulut, uzak sunucu veya harici hızlandırıcı kullanılmaz. Sistem kurulumdan sonra internet bağlantısı olmadan çalışır. Kamera görüntüsü istenirse kart üzerindeki yerel ağ adresi üzerinden bir tarayıcıya MJPEG akışı ve JSON durum bilgisi olarak sunulur; HDMI monitör gerekmez. Çalışma sırasında insan görüntüsü işlenmez; senaryo yalnızca nesnelerle sınırlıdır.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S SoC; C7x DSP + MMA üzerinde TIDL hızlandırıcı).
- **Çevre birimi:** Logitech HD Pro Webcam C920, USB üzerinden doğrudan karta bağlı. Kartta `/dev/video2` olarak görünür (`/dev/video0` ve `/dev/video1` wave5 video kodek aygıtlarıdır, kamera değildir).
- **Kamera ayarı:** 1280x720, MJPG, 30 kare/sn (V4L2 arka ucu). İlk açılıştaki bulanık/yanlış pozlanmış kareler atlanır.
- **Haberleşme:** Kart ile bilgisayar arasında USB-Ethernet kablosu (kart IP `10.42.0.22`); canlı görüntü tarayıcıda `http://10.42.0.22:8090` adresinden izlenir.
- **Yazılım ortamı:** T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + `t3-gem-o1-edgeai` 11.0; ONNX Runtime 1.15 (`TIDLExecutionProvider`), OpenCV 4.5, NumPy 1.26, PyYAML 5.4.

![Koridor kamerasından örnek kare](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + `t3-gem-o1-edgeai` 11.0. TIDL hızlandırıcısı root yetkisi ister. Değerlendirme betiği `/opt/t3-edgeai-env` ortam değişkenlerini kendisi yükler.

```bash
# 1. Takım klasörüne gir (repo kökünden)
cd takimlar/indoorguard

# 2. Python bağımlılıkları (referans ortamda hazır olanlar dışında Flask)
python3 -m pip install -r requirements.txt

# 3. test-seti/ üzerinde değerlendirme (repo kökünden, root ile)
cd ../..
sudo python3 olcum/calistir.py --takim indoorguard
```

`degerlendir.sh` yalnızca `test-seti/goruntuler` ve `test-seti/etiketler` klasörlerindeki veriyi kullanır, modeli TIDL üzerinde çalıştırır ve `$CIKTI_DIZINI/sonuc.json` dosyasını yazar. Ek ayrıntılı çıktı aynı dizinde `detaylar.json` olarak saklanır.

Canlı kamera görüntüsünü tarayıcıya vermek için (kartta root ile):

```bash
source /opt/t3-edgeai-env
cd takimlar/indoorguard
# Kamerayı config'teki 1280x720 çözünürlükte kullan (640x480'e düşürmek tespit puanlarını belirgin azaltır)
python3 tools/hdmi_view.py --config configs/scene.corridor.tidl.yaml \
  --http-port 8090 --show-below 0.15
# Tarayıcıda: http://<kart-ip>:8090
```

Alternatif Flask uygulaması (8080 portu, aynı model ve risk motoru):

```bash
source /opt/t3-edgeai-env
cd takimlar/indoorguard
PYTHONPATH=src python3 -m indoorguard.app --config configs/scene.corridor.tidl.yaml \
  --source webcam --host 0.0.0.0 --port 8080
```

Uygulamadaki uyarı eşiği `configs/scene.corridor.tidl.yaml` içinde `model.conf: 0.60` olarak ayarlanmıştır; yalnızca güven puanı 0.60 ve üzeri tespitler takip ve risk hesabına girer. Değerlendirme betiği ise tam kesinlik-duyarlılık eğrisini ölçmek için ayrı `configs/eval.tidl.yaml` dosyasında `conf: 0.001` kullanır.

## Model

- **Mimari:** YOLOv8n tabanlı, 14 sınıflı nesne tespiti modeli; giriş `1x3x320x320` float32 (letterbox 320, dolgu 114, BGR->RGB, 0-1 normalizasyon), çıkış `1x18x2100` (4 kutu + 14 sınıf, 3 ölçek x 2100 çapa).
- **Model biçimi:** ONNX; TIDL hızlandırıcısı için iki parçalı yapı: `model/model_tidl.onnx` (TIDL alt grafiği, 6 ham başlık çıkışı) + `model/postproc.onnx` (CPU üzerinde sınıf konvolüsyonu ve DFL kuyruğu) + `model/tidl_artifacts/`. Karşılaştırma ve CPU geri dönüşü için özgün tek parça model `model/merged_best.onnx` olarak da eklenmiştir.
- **Model dosyaları:** [`model/`](model/model_tidl.onnx) klasörü (tüm dosyalar depo içinde, indirme gerektirmez).
- **Görev türü:** Nesne tespiti (bounding box) ve kural tabanlı göreli çarpışma riski uyarısı.
- **Başarım metriği ve gerekçesi:** mAP@0.5 (IoU 0.50'de sınıf başına ortalama kesinliklerin ortalaması). Nesne tespitinde hem konum hem sınıf doğruluğunu tek bir ölçümde birleştirdiği ve eşik seçiminden bağımsız olduğu için tercih edilmiştir. Ek olarak mAP@0.5:0.95, gecikme ve FPS raporlanır.
- **Eğitim verisi:** Ultralytics HomeObjects-3K eğitim bölümü (2.283 görüntü, 12 sınıf; lisans AGPL-3.0) + bu proje için koridorda toplanan 176 görüntü (30 boş negatif dahil; `chair`, `box`, `bag` etiketleriyle). Birleşik veri 14 sınıfla eğitilmiştir. Veri setinin tamamı depoda paylaşılmamaktadır; niteliği ve etiketleme biçimi burada belirtilmiştir.
- **Test verisi:** Eğitim ve TIDL kalibrasyonu tamamlandıktan sonra 18 Aralık 2026'da aynı C920 kamerasıyla koridorda iki oturumda çekilen 32 ham kare; `test-seti/` klasöründe `siniflar.txt`, `goruntuler/` ve `etiketler/` olarak yer alır. Karton kutu koridorun ortasına yakın (~1-2 m), orta (~3 m) ve uzak (~6 m) mesafede ve sol kenarda; sandalye yakın ve uzak mesafede çekildi. Görüntüler YOLO biçiminde elle etiketlendi (sandalye ve kutu). Kareler eğitim veya kalibrasyon görüntüleriyle çakışmaz; senaryo tablosu ve etiketleme kapsamı `test-seti/README.md` dosyasındadır.
- **Kapsam dışı sınıf:** Model 14 sınıfla eğitildiği için `bag` (sırt çantası) sınıf listesinde durur, ancak canlı testte ve kart üzerinde güvenilir algılanmadığı için (yakın mesafede güven puanı ~0.1, orta ve uzak mesafede tespit yok) uyarı üreten sınıflardan çıkarılmış ve test setine alınmamıştır.
- **Eğitim süreci:** Önceden HomeObjects-3K üzerinde eğitilmiş YOLOv8n denetim noktasından ince ayar; Colab T4 üzerinde 40 epoch, `imgsz=640`, `batch=16`, `lr0=0.001`, `freeze=10`, `patience=10`; erken durma ~35. epoch'ta gerçekleşti. Eğitim ve dönüştürme betikleri [`training/`](training/finetune-colab.ipynb) altındadır.
- **Hızlandırıcıya derleme:** TI Edge AI SDK TIDL araçları `11_00_06_00`, `tensor_bits=16`, `accuracy_level=1`, 25 kalibrasyon karesi / 25 iterasyon. Modeldeki tüm SiLU aktivasyonları, TIDL'in 11_00_06_00 sürümündeki çoklu bağımsız aktivasyon hatasını aşmak için 3x3 derinlemesine konvolüsyon + Clip + Mul ile HardSwish benzeri biçime dönüştürülmüştür. Derleme betiği ve dönüştürme betikleri `training/` altındadır (`training/compile_model.py`, `training/make_activation_workarounds.py`, `training/compile_tidl.sh`).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Ana gövde ve tüm 266 düğüm C7x DSP üzerinde TIDL alt grafiğinde (0 CPU düğümü) çalışır; yalnızca sınıf konvolüsyonu + DFL kuyruğu ve kutuların NMS/çözümlemesi CPU üzerinde `postproc.onnx` ve NumPy ile yapılır. NetLog'da `TIDL_BatchNormLayer` yoktur (117 Convolution, 63 EltWise, 13 Concat, 7 Data, 6 Pooling, 2 Resize, 16 Slice).
- **Hazır model kullanıldıysa:** Başlangıç ağırlıkları Ultralytics YOLOv8n ve HomeObjects-3K ile eğitilmiş modelden gelir; Ultralytics YOLOv8 ve HomeObjects-3K AGPL-3.0 lisanslıdır. Kullanılan üçüncü taraf bileşenler ve lisansları "Takım ve lisans" bölümündedir.

## Sonuçlar

`olcum/calistir.py --takim indoorguard` komutuyla bağımsız `test-seti/` üzerinde elde edilen sonuçlar (TIDL 16-bit, 320 giriş, NMS IoU 0.45):

| | Değer |
|---|---|
| mAP@0.5 | 0.4329 |
| mAP@0.5:0.95 | 0.3686 |
| Sınıf AP@0.5 (sandalye / kutu) | 0.3992 / 0.4667 |
| Örnek sayısı / etiket sayısı | 32 / 51 |
| FPS | 12.65 |
| Gecikme ortalama / p95 (ms) | 79.08 / 116.00 |

Ölçüm: 18 Aralık 2026, kart yeniden başlatıldıktan sonra `sudo python3 olcum/calistir.py --takim indoorguard` (internetsiz mod, durum `basarili`).

`sonuc.json` dosyasının tamamı değerlendirme çıktısında `cikti/sonuc.json` olarak saklanır; sınıf başına AP değerleri `ek_metrikler` alanında ve `detaylar.json` dosyasında bulunur.

Değerlendirme, tam kesinlik-duyarlılık eğrisini ölçmek için `configs/eval.tidl.yaml` içinde `conf: 0.001` kullanır; canlı uygulama ise `configs/scene.corridor.tidl.yaml` içindeki eşikle çalışır. Düşük eşikte kare başına çok sayıda aday kutu oluştuğu için gecikme, canlı uygulamadaki tipik değerden yüksektir.

Karşılaştırma (aynı 32 kare, nicemlenmemiş `model/merged_best.onnx`, `configs/eval.cpu.yaml`, geliştirme bilgisayarında CPU ile): mAP@0.5 = 0.7431, mAP@0.5:0.95 = 0.4786, sandalye / kutu AP@0.5 = 0.8195 / 0.6667. Kart üzerindeki TIDL 16-bit modeli her iki sınıfta da düşüş göstermektedir; aradaki fark TIDL dönüşümünden kaynaklanır.

**Yorum ve sınırlamalar:** Test seti tek bir koridorda, tek kamerayla ve iki oturumda çekilmiştir; aynı senaryodaki kareler birbirine çok benzediği için sonuçlar 32 bağımsız örneğe göre daha az genellenebilir. TIDL 16-bit modeli nicemlenmemiş modele göre mAP@0.5'te yaklaşık 0.31 puan geride kalmaktadır (en çok sandalyede). Daha yüksek doğruluk için bu kamera açısından etiketlenmiş ek veriyle ince ayar ve TIDL kalibrasyonunun bu görüntülerle yenilenmesi gerekir.

## Demo videosu

DEMO_VIDEOSU_GUNCELLENECEK

Şartname gereksinimleri: 30-90 saniye, kesintisiz ve kurgusuz canlı çalışma çekimi; kartın, düzeneğin ve gerçek ortamda gerçek zamanlı çalışmanın görünmesi; test verisinin model başarımında avantaj yaratmadığının gösterilmesi; YouTube'da liste dışı ya da herkese açık bağlantı.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Önceki bir HomeObjects-3K taban modeli üzerine bu proje kapsamında koridor görüntüleriyle ince ayar yapılmış; 14 sınıflı model T3 Gemstone O1'in TIDL hızlandırıcısına uyarlanmıştır. TIDL 11_00_06_00'deki çoklu bağımsız aktivasyon hatasını aşmak için SiLU aktivasyonlarını konvolüsyona birleşen HardSwish benzeri işlemlere dönüştüren model dönüşümü geliştirilmiş, model iki parçalı (TIDL gövde + CPU kuyruk) olarak derlenmiş ve 16-bit yapılandırmada tekrarlanabilir sonuçlar doğrulanmıştır. Takipçi, göreli çarpışma riski durum makinesi, kamera yakalama düzeltmeleri, tarayıcı tabanlı çevrimdışı görüntüleyici ve değerlendirme betikleri bu yarışma süresinde yazılmıştır.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde kod yazımı, TIDL derleme hata ayıklaması, model dönüştürme betikleri, test/değerlendirme betikleri ve dokümantasyon taslağı için yapay zekâ kodlama asistanlarından (Claude ve OpenCode üzerinde bir dil modeli) yararlanılmıştır. Model eğitimi Google Colab üzerinde Ultralytics YOLOv8 ile yapılmıştır. Tüm çıktılar kart üzerinde test edilmiş ve doğrulanmıştır.

## Takım ve lisans

- **Takım:** IndoorGuard
- **Takım Kaptanı:** [aysgp](https://github.com/aysgp)
- **Üyeler:** aysgp
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Ultralytics YOLOv8 (model mimarisi, eğitim ve ONNX dışa aktarma) — AGPL-3.0 — https://github.com/ultralytics/ultralytics
  - HomeObjects-3K veri seti (Ultralytics) — AGPL-3.0 — https://docs.ultralytics.com/datasets/detect/homeobjects-3k/
  - ONNX Runtime — MIT — https://github.com/microsoft/onnxruntime
  - OpenCV — Apache-2.0 — https://github.com/opencv/opencv
  - NumPy — BSD-3-Clause — https://github.com/numpy/numpy
  - PyYAML — MIT — https://github.com/yaml/pyyaml
  - Flask — BSD-3-Clause — https://github.com/pallets/flask
  - Texas Instruments Edge AI SDK / TIDL araçları ve çalışma zamanı — TI lisansı — https://github.com/TexasInstruments/edgeai-tidl-tools
