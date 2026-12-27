# SigmaFOD-TileNPU

Havacılık pist ve apronlarında milimetrik yabancı cisim hasarını (FOD — *Foreign Object Debris*) önlemek amacıyla yüksek çözünürlüklü kamera akışını %20 örtüşmeli 2×2 dilimlere bölerek **T3 Gemstone O1**'in iki C75x-MMA NPU çekirdeğinde (`core_number=1` ve `core_number=2`) eşzamanlı işleyen ve kart üstü yerleşik **9-eksen `ICM-20948` SPI IMU** eğim-homografisiyle cisimlerin `(X_cm, Y_cm)` yer koordinatlarını çıkaran, tamamen çevrimdışı çalışan uçta yapay zekâ (Edge AI) görev bilgisayarı.

| Temel Gösterge (T3 Gemstone O1 — `olcum/calistir.py`) | Değer |
|---|---|
| **Birincil Metrik (`mAP@0.5`)** | **`0.7316`** *(Tek-kare NPU: `0.4582` → **+27.3 puan**)* |
| **Mikro-FOD Yakalama (`small_object_recall`)** | **`%86.9`** *(Tek-kare NPU: `%37.2` → **2.34×**)* |
| **Çift-C7x NPU Hızı / Gecikmesi** | **`9.82 FPS`** *(~39.3 dilim/sn, `101.81 ms` ort. / `107.34 ms` p95)* |
| **NPU vs. ARM Cortex-A53 CPU Hızlanması** | **`21.9×` (~22 kat)** *(`2232.0 ms` → `101.81 ms`)* |
| **NPU Delegasyonu & Model Boyutu** | **`191 / 207` düğüm (>%99.6 FLOPs NPU'da)** · Toplam **`14 MB`** |

## Problem ve kullanım senaryosu

İHA ve hava aracı pistlerinde kalan milimetrik cıvata, somun, pul, emniyet teli ve metal parçaları (FOD), motor hasarına, lastik kesilmesine ve kırım riskine yol açar. Standart tek-kare (`416×416`) nesne tespiti yaklaşımları `1920×1080` veya `1200×1200` bir pist karesini doğrudan küçülttüğünde 1.5–2.5 metre mesafedeki M6 bir somun 4–6 piksele düşerek görünmez olur.

Uygulamanın bulut ya da harici bilgisayar yerine doğrudan **T3 Gemstone O1** üzerinde (uçta) çalışmasının temel gerekçeleri şunlardır:
- **Bant genişliği ve gecikme kısıtı:** Pist tarayan İHA veya otonom apron aracından sıkıştırmasız yüksek çözünürlüklü görüntü akışını kablosuz hatla buluta aktarmak yüksek gecikme ve kopma riski doğurur; uçta çıkarım ile ~100 ms altında yerel alarm üretilir.
- **Çevrimdışı operasyon güvenilirliği:** Açık pist ve saha koşullarında internet, hücresel ağ veya harici işlemciye ihtiyaç duymadan deterministik gerçek zamanlı çıkarım sağlanır.
- **Donanımsal sensör eşzamanlılığı:** Kart üstü yerleşik `ICM-20948` 9-eksen SPI IMU verisi kamera karesiyle aynı donanım üzerinde anlık eşleştirilerek kamera eğimine (*pitch/roll*) göre kompanze edilmiş `(X_cm, Y_cm)` yer koordinatı hesaplanır ve kart üstü durum LED'leri doğrudan sürülür.

## Donanım düzeneği

- **Ana Kart:** T3 Gemstone O1 (TI AM67A / J722S — 4× Cortex-A53, 2× C75x+MMAv2 toplam 4 TOPS NPU)
- **Kamera:** Logitech C270 USB UVC Kamera (`046d:0825`, `MJPG`, doğrudan O1 USB portuna bağlı — `/dev/video2`)
- **Ataletsel Sensör:** Kart üstü yerleşik `ICM-20948` 9-eksen SPI IMU (`/dev/spidev0.3`, harici paket gerektirmeyen saf Python Linux `ioctl` sürücüsü)
- **Görsel Çıktı ve Fiziksel Uyarı:** T3 Gemstone O1 HDMI çıkışı (HDMI-to-VGA dönüştürücü ile harici monitöre `/dev/fb0` tam ekran canlı HUD) ve kart üstü durum LED'leri (`/sys/class/leds/GREEN`, `/sys/class/leds/RED`)

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: **T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04)** + **`t3-gem-o1-edgeai` 11.0** (`SDK: 11_00_00`).

Kurulum tamamlandıktan sonra tüm uygulama ve değerlendirme betiği internet bağlantısı olmadan çalışır.

```bash
# 1. Kurulum (sistemdeki t3-onnxruntime korunur; yalnizca ek hafif paketler kurulur)
pip install -r requirements.txt

# 2. Bagli USB kameranin /dev/videoX numarasini gormek icin (T3-GEM-O1'de genelde 2)
v4l2-ctl --list-devices

# 3. Canli uygulamayi dogrudan HDMI monitor (/dev/fb0) uzerinde calistirma (Minimal OS)
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/live_demo.py --model-dir model --camera 2 --conf 0.45 --cam-height-cm 40 --mount-pitch-deg 45 --output-mode fb0'

# 3b. (Alternatif) Monitorsuz kullanimda yerel ag tarayicisindan (http://<KART_IP>:8080) izleme
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/live_demo.py --model-dir model --camera 2 --conf 0.45 --cam-height-cm 40 --mount-pitch-deg 45 --output-mode mjpeg --port 8080'

# 4. test-seti/ ile cevrimdisi resmi degerlendirme (repo kok dizininden)
sudo python3 olcum/calistir.py --takim mertk
```

## Model

- **Mimari:** **`YOLOX-Nano-TI-Lite`** (`416×416`, 6 havacılık FOD sınıfı: `bolt_nut`, `washer`, `wire_metal`, `clamp_tool`, `plastic_debris`, `stone_fod`; TI AM67A NPU dostu `conv_focus=True`, `split_max_pool_kernel=True`, `depthwise=False`, `act="relu"`). Yüksek çözünürlüklü karelerde %20 örtüşmeli **2×2 paralel dilimleme (*SAHI-Edge*)** ve vektörize **Cross-Tile IoS-NMS** (`src/tiled_infer.py`) ile çalıştırılır; canlı HUD için `src/live_demo.py` üzerinde sınıftan bağımsız tekil kutu filtresi uygulanır.
- **Model biçimi:** Statik `batch=1`, Opset-11 ONNX (`yolox_fod.onnx`, `8.6 MB`) + TI TIDL SDK 11.0 karma hassasiyetli (W8A8 + 16-bit tespit başlığı) derlenmiş `artifacts/` (`5.4 MB`).
- **Model dosyaları:** Toplam **`14 MB`** (`<50 MB` sınırı altında) olduğundan `model/yolox_fod.onnx` ve `model/artifacts/` doğrudan repo içinde yer alır; harici indirme bağlantısına ihtiyaç yoktur.
- **Görev türü:** Yüksek çözünürlüklü paralel dilimlemeli nesne tespiti (mikro-FOD tespiti).
- **Başarım metriği ve gerekçesi:** Birincil metrik **`mAP@0.5`** seçilmiştir. Milimetrik cıvata, somun ve tel gibi hedeflerde 1–2 piksellik kutu kayması yüksek IoU eşiklerini orantısız cezalandırırken, `mAP@0.5` hem sınıf doğruluğunu hem de pist üzerindeki yabancı cismin yakalanma hassasiyetini en dengeli biçimde ölçer. İkincil metrikler olarak `small_object_recall`, `mAP@0.5:0.95`, `precision`, `recall`, `fps` ve `gecikme_ort_ms` / `gecikme_p95_ms` raporlanır.
- **Eğitim verisi:** Açık kaynaklı **FOD-A v2.1** (`github.com/FOD-UNOmaha/FOD-data`, MIT Lisansı; gerçek havalimanı/pist asfaltı üzerinde 30.000+ etiketli FOD örneği, 6 havacılık üst-sınıfına haritalanmıştır; %75 eğitim / %10 doğrulama / %15 test ayrımı; sıfır kişisel veri/yüz/plaka).
- **Test verisi:** `test-seti/` klasörü resmi Nesne Tespiti biçimindedir (`siniflar.txt`, `goruntuler/`, `etiketler/`, 120 adet `1200×1200` 3×3 pist mozaiği). Yalnızca eğitim ve kalibrasyondan tamamen ayrılmış %15'lik `FOD-A` test bölümünden deterministik (`seed=42`) olarak üretilmiştir; eğitim/kalibrasyon verisiyle sıfır kesişim içerir.
- **Eğitim süreci:** TI `YOLOX-Nano-TI-Lite` COCO başlangıç ağırlıkları üzerinden NVIDIA L4 GPU ortamında 40 epoch FP16 fine-tuning yapılmıştır (`training/prepare_dataset.py`, `training/train_yolox_colab.py`, `training/SigmaFOD_Colab.ipynb`).
- **Hızlandırıcıya derleme:** x86_64 Ubuntu 22.04 (WSL2) üzerinde `edgeai-tidl-tools` `11_00_06_00` (`export SOC=am67a`, `advanced_options:c7x_firmware_version="11_00_00_00"`, 50 eğitim karesiyle PTQ kalibrasyon, `tensor_bits=8` + tespit başlığı `1×1` konvolüsyon çıkışlarında `output_feature_16bit_names_list` ile 16-bit karma hassasiyet, `deny_list="ScatterND,Slice,Sigmoid,Reshape,Transpose"`) ile derlenmiştir (`training/compile_tidl.py`).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Modeldeki **207 düğümün 191'i (%92.3 düğüm, toplam FLOPs/MAC işlem yükünün >%99.6'sı)** — omurga (`YOLOPAFPN`), FPN/PAN boyun ve tüm tespit başlığı konvolüsyonları — iki bağımsız `batch=1` oturumla `C7x_1` (`core_number=1`) ve `C7x_2` (`core_number=2`) C75x-MMA NPU çekirdeklerinde çalışır. Yalnızca son çıkış katmanındaki 16 hafif post-processing düğümü (`Slice`, `Sigmoid`, `ScatterND`, `Reshape`, `Transpose`), Cross-Tile IoS-NMS ve canlı IMU homografi hesabı sayısal hassasiyeti korumak amacıyla ARM Cortex-A53 CPU üzerinde (<1 ms) yürütülür.

![TIDL NPU Delegasyon Şeması](docs/runtimes_visualization.svg)

- **Hazır model kullanıldıysa:** Başlangıç ağırlığı `TexasInstruments/edgeai-yolox` (`yolox_nano_ti_lite_26p1_41p8_checkpoint.pth`, Apache-2.0 Lisansı) üzerine `FOD-A v2.1` (MIT) ile 40 epoch fine-tuning yapılmıştır.

## Sonuçlar

T3 Gemstone O1 (`T3 Gemstone OS Minimal v2026.1` + `t3-gem-o1-edgeai 11.0`) üzerinde `sudo python3 olcum/calistir.py --takim mertk` ve ek donanım ablasyonlarıyla **120 adet `1200×1200` test mozaiği** üzerinde elde edilen gerçek kart sonuçları:

| Metrik (`test-seti/`, 120 kare) | **Çift-C7x 2×2 Tiled (Karma NPU)** | Tek-C7x 2×2 Tiled (INT8 NPU) | Tek-Kare 416×416 (NPU) | Yalnız CPU (Cortex-A53 FP32) |
|---|---|---|---|---|
| **`mAP@0.5` (Birincil Metrik)** | **`0.7316`** | `0.6970` | `0.4582` | `0.7800` |
| **`mAP@0.5:0.95`** | **`0.5157`** | `0.3774` | `0.2344` | `0.5995` |
| **`recall` (Genel Yakalama)** | **`0.8891` (%88.9)** | `0.8744` (%87.4) | `0.6994` (%69.9) | `0.9074` (%90.7) |
| **`small_object_recall` (Mikro-FOD)** | **`0.8689` (%86.9)** | `0.7978` (%79.8) | `0.3716` (%37.2) | `0.8907` (%89.1) |
| **`precision`** | **`0.6630`** | `0.6123` | `0.5187` | `0.6904` |
| **FPS** | **`9.82 FPS`** *(~39.3 dilim/sn)* | `6.25 FPS` | `22.84 FPS` | `0.45 FPS` |
| **Gecikme ortalama / p95 (ms)** | **`101.81 / 107.34 ms`** | `160.12 / 161.42 ms` | `43.78 / 44.99 ms` | `2232.0 ms` |

### NPU Hızlanması, Çift-Çekirdek Ölçekleme ve Kuantizasyon Analizi
- **NPU vs. CPU Hızlanma:** Aynı 2×2 Tiled SAHI-Edge hattında Çift-C7x NPU (`101.81 ms`), yalnız ARM Cortex-A53 CPU'ya (`2232.0 ms`) kıyasla **21.9× (~22 kat) hızlanma** sağlamıştır.
- **Çift-C7x Paralel Ölçekleme:** `core_number=1` ve `core_number=2` ile iki bağımsız `batch=1` oturum paralel çalıştırıldığında gecikme tek çekirdekteki `160.12 ms` (`6.25 FPS`) seviyesinden **`101.81 ms` (`9.82 FPS`)** seviyesine inerek **+%57 gerçek donanım hızlanması** elde edilmiştir.
- **2×2 Tiled SAHI-Edge vs. Tek-Kare Kazancı:** Tek-kare 416×416 NPU yaklaşımı mikro-FOD hedeflerin yalnızca **%37.2**'sini yakalayabilirken (`mAP@0.5 = 0.4582`), 2×2 paralel dilimleme bunu **%86.9**'a (**2.34 kat**) ve `mAP@0.5`'i **`0.7316`**'ya (**+27.3 puan**) çıkarmıştır.
- **TIDL Kuantizasyon Mühendisliği (`0.0099 → 0.6981 → 0.7316`):**
  1. İlk saf INT8 derlemede (`207/207` düğüm) YOLOX başlığındaki `ScatterND` NPU içine girince çıkış tensörü bozulmuştu (`mAP@0.5 = 0.0099`).
  2. `deny_list="ScatterND,Slice,Sigmoid,Reshape,Transpose"` ile 16 son çıkış düğümü FP32 CPU'da bırakılınca `mAP@0.5` **`0.6981`**'e yükseldi (`mAP@0.5:0.95 = 0.3819`).
  3. Tespit başlığı `1×1` konvolüsyon çıkışları (`reg_preds`, `obj_preds`, `cls_preds`, `stem`) `output_feature_16bit_names_list` ile **16-bit karma hassasiyette** korununca gecikme neredeyse hiç artmadan (`+0.48 ms`) `mAP@0.5` **`0.7316`**'ya, `mAP@0.5:0.95` **`0.5157`**'ye (**+13.4 puan**) ve `small_object_recall` **`%86.9`**'a (FP32'nin yalnızca 2.2 puan altına) yükselmiştir.

## Demo videosu

- **Canlı Demo Videosu (YouTube — Tek Plan, Kurgusuz):** https://youtu.be/uNi4NMX3CuM

Videoda T3 Gemstone O1 kartının harici bilgisayar veya bulut bağlantısı olmadan doğrudan bağlı USB UVC kamera ve HDMI monitörle gerçek zamanlı (~10 FPS) çalışması, temiz yüzeyde kart üstü yeşil LED, gerçek cıvata/pul/somun bırakıldığında anlık tespit + `(X_cm, Y_cm)` yer koordinatı + kırmızı alarm LED'i, canlı nesne ekleme/yer değiştirme tepkisi ve kart üstü `ICM-20948` IMU eğim açılarının gerçek zamanlı güncellenmesi kesintisiz tek çekimde gösterilmektedir.

## Bu yarışmadaki katkı

Proje bu yarışma için sıfırdan geliştirilmiştir. T3 Gemstone O1'in çift C75x-MMA (2×2 TOPS) NPU mimarisine özel paralel 2×2 SAHI-Edge dilimleme hattı (`src/tiled_infer.py`), `FOD-A v2.1` 6-sınıf dönüştürme ve `1200×1200` mozaik hazırlama betiği (`training/prepare_dataset.py`), `YOLOX-Nano-TI-Lite` fine-tuning akışı (`training/train_yolox_colab.py`, `training/SigmaFOD_Colab.ipynb`), SDK 11.0 karma hassasiyetli TIDL derleme hattı (`training/compile_tidl.py`), harici bağımlılıksız Linux `ioctl` SPI `ICM-20948` IMU homografi ve LED kontrol modülü (`src/imu_homography.py`) ile Minimal OS `/dev/fb0` canlı demo uygulaması (`src/live_demo.py`) bu yarışma kapsamında oluşturulmuştur.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde kod iskeleti oluşturma, TIDL derleme parametrelerinin ve dokümantasyonun düzenlenmesi amacıyla üretken yapay zekâ kodlama asistanı kullanılmıştır; tüm mimari kararlar, veri hazırlama, model eğitimi, donanım testleri ve canlı demo çekimleri katılımcı tarafından gerçekleştirilmiştir.

## Takım ve lisans

- **Takım:** mertk
- **Takım Kaptanı:** `@merttky`
- **Üyeler:** `@merttky`
- **Danışman:** Yok (üniversite / bireysel katılım)
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - `YOLOX-Nano-TI-Lite` (`TexasInstruments/edgeai-yolox`, Apache-2.0)
  - `FOD-A v2.1` (`github.com/FOD-UNOmaha/FOD-data`, MIT)
  - `onnxruntime` / `t3-onnxruntime` (MIT), `opencv-python-headless` (Apache-2.0), `NumPy` (BSD-3-Clause), `Pillow` (HPND)
