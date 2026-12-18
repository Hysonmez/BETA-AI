# ErgeneCore: FOD Detection on T3 Gemstone O1

Havacılık güvenliğini artırmak amacıyla T3 Gemstone O1 kartı üzerinde pist ve taksi yollarındaki yabancı maddeleri (FOD) gerçek zamanlı tespit eden yerel Edge AI sistemi.

## Problem ve kullanım senaryosu

Havalimanı pist ve taksi yollarındaki vida, somun, rondela, tel, el aleti ve plastik kalıntı gibi yabancı maddeler (FOD) uçak motorlarına emilerek veya lastiklere zarar vererek ciddi uçuş güvenliği riskleri oluşturur. Geleneksel denetim yöntemleri manuel kontrole veya yüksek bant genişliği gerektiren merkezi sunuculara dayanır.

Bu proje, Texas Instruments AM67A işlemcili T3 Gemstone O1 kartının 4 TOPS gücündeki C7x DSP / MMA derin öğrenme hızlandırıcısını kullanarak FOD tespitini tamamen kart üzerinde, bulut bağlantısı olmadan ve düşük gecikmeyle gerçekleştirir. İki aşamalı hibrit çıkarım mimarisi:

1. Donanım hızlandırıcılı tam-graf evrişimsel algılama (`YOLOX-s-lite` + `uint8` giriş dönüşümü + TIDL INT8 / 16-bit karma hassasiyet; canlı kamerada çift C7x mevcutsa `c7x_1` tam kare + `c7x_2` dinamik hedef yakınlaştırma `--dual-zoom`).
2. FOD problemine özgü CPU üzerinde çalışan sınıf oylamalı iki aşamalı ByteTrack tarzı zamansal kalıcılık takibi (`FODTracker`), piksel+kutu tabanlı boş pist arka plan kalibrasyonu (`StaticBackgroundCalibrator`), opsiyonel hibrit değişim tespiti (`UnknownFOD`), kart üstü `ICM-20948` SPI IMU sarsıntı koruması, 3×3 pist sektör haritası, MP4/fotoğraf/CSV/JSON kanıt kayıtlı canlı Web FOD Radar arayüzü.

## Donanım düzeneği

- **Geliştirme kartı:** T3 Gemstone O1 (TI AM67A, 4 TOPS C7x/MMA hızlandırıcı)
- **Kamera:** Logitech C310 HD 720p USB UVC Kamera (`1280×720 MJPG @ 30 FPS`) veya Raspberry Pi Camera v1.3 (`OV5647`, 22→15 pin CSI0, `1920×1080 RAW10` + yazılımsal Bayer Gamma / AE / AWB ISP)
- **Yardımcı Sensör:** T3 Gemstone O1 dahili 9 eksen `ICM-20948` SPI IMU (`/dev/spidev0.3` üzerinden sarsıntı algılama, sensör yoksa otomatik devre dışı)
- **Güç:** USB-C PD (5-9V / 3A)
- **Demo ortamı:** Pist şeridi maketi, gerçek FOD nesneleri (vida, somun, rondela, tel, el aletleri, plastik parçalar) ve Minimal OS üzerinden tarayıcıyla izlenen yerel ATC Mission Control Web FOD Radar paneli (`http://<o1-ip>:8080`)

| T3 Gemstone O1 + CSI0 OV5647 + Pist Maketi | Genel Atölye Kurulumu ve Canlı Web FOD Radar |
|---|---|
| ![Düzenek](docs/duzenek.jpg) | ![Genel Düzenek](docs/duzenek_genel.jpg) |

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
git clone https://github.com/TheChefMamii/Ergene-Core.git
cd Ergene-Core
pip3 install -r takimlar/ergene-core/requirements.txt
sudo python3 takimlar/ergene-core/src/infer.py --camera auto --web-port 8080 --model takimlar/ergene-core/model/model.onnx --artifacts takimlar/ergene-core/model/artifacts --classes takimlar/ergene-core/model/siniflar.txt --enhance-lowlight
sudo python3 olcum/calistir.py --takim ergene-core
```

## Model

- **Mimari:** YOLOX-s-lite (`CSPDarknet` + `YOLOXPAFPN` + `YOLOXHead`, `ReLU` aktivasyonu, `widen_factor=0.5`), giriş boyutu `416×416` BGR (`uint8`, `[0, 255]`, sol-üst köşe hizalı letterbox, dolgu değeri `114`).
- **Model biçimi:** ONNX (`model.onnx`, graf girişi `uint8` → dahili `Cast` ile tam-graf C7x aktarımı) + `model.prototxt` (`confidence_threshold: 0.01`) + TI TIDL AM67A derlenmiş artifact klasörü (`model/artifacts/`, `0x20250429` O1 firmware uyumlu).
- **Model dosyaları:** `takimlar/ergene-core/model/` altında (`model.onnx`, `model.prototxt`, `artifacts/`, `siniflar.txt`, `SHA256SUMS`).
- **Görev türü:** Nesne tespiti (31 sınıf).
- **Başarım metriği ve gerekçesi:** Ana metrik `mAP@0.5`; pist üzerindeki vida, somun, çivi ve tel gibi milimetrik nesnelerde kaçırılan her cisim motor hasarı riski taşıdığı için 0.5 IoU eşiğinde yüksek geri çağırma (recall) ve sınıf dengeli doğruluk en uygun ölçüttür. İkincil metrikler olarak `mAP@0.5:0.95`, `AR@100`, uçtan uca toplu iş hacmi (`FPS = N / wall_sec`), ortalama / p95 çıkarım gecikmesi (ms) ve saf C7x silikon süresi (`c7x_ort_ms`) raporlanır.
- **Eğitim verisi:** FOD-A v2.1 veri seti (arXiv:2110.03072, Academic/Research lisansı, 400×400, 31 sınıf: `AdjustableClamp`, `AdjustableWrench`, `Battery`, `Bolt`, `BoltNutSet`, `BoltWasher`, `ClampPart`, `Cutter`, `FuelCap`, `Hammer`, `Hose`, `Label`, `LuggagePart`, `LuggageTag`, `MetalPart`, `MetalSheet`, `Nail`, `Nut`, `PaintChip`, `Pen`, `PlasticPart`, `Pliers`, `Rock`, `Screw`, `Screwdriver`, `SodaCan`, `Tape`, `Washer`, `Wire`, `Wood`, `Wrench`) + sızıntısız 2.000 boş zemin negatif kırpması.
- **Test verisi ve veri sızıntısı önleme:** `test-seti/` klasöründe YOLO normalize biçiminde 300 görüntü ve etiket bulunur (`siniflar.txt`, `goruntuler/`, `etiketler/`). FOD-A 151 video sekansının 15 FPS ardışık karelerinden oluştuğu için rastgele kare bölmesi zamansal veri sızıntısına (data leakage) yol açmaktadır. Bu projede 28 çoklu-sekans sınıfı tamamen ayrık video sekanslarıyla (~%80 eğitim / ~%20 doğrulama) bölünmüş, tek sekanslı 3 sınıfta (`AdjustableWrench`, `Tape`, `Wood`) ise ilk %72 eğitim ve son %18 doğrulama arasına %10'luk zamansal karantina tamponu bırakılmıştır. `test-seti/` yalnızca sızıntısız doğrulama kümesinden, 31 sınıfı ve 6 çevre koşulunu (`Dry/Wet × Bright/Dim/Dark`) kapsayacak şekilde üretilmiştir; eğitim ve TIDL kalibrasyonunda kesinlikle kullanılmamıştır.
- **Eğitim süreci:** `edgeai-tensorlab` (`edgeai-mmdetection`) altyapısıyla `YOLOX-s-lite` üzerinde 30 epoch (`ep25_ema` ağırlığı seçildi) fine-tuning. Küçük FOD nesnelerinin yok olmasını önlemek için `RandomAffine` ölçek aralığı `(0.5, 1.5)` ile sınırlandırılmış, boş zemin sahte tespitlerini azaltmak için 2.000 sızıntısız negatif kırpma eklenmiş, renk/ışık genellemesi için `YOLOXHSVRandomAug` uygulanmıştır.
- **Hızlandırıcıya derleme:** TI `tidl-tools` (`11_00_06_00`, hedef `AM67A`, `platform=J7`, `version=11.1`, `c7x_firmware_version=11_00_00_00`) ile `TIDLCompilationProvider` kullanılarak 8-bit per-channel PTQ (`quantization_scale_type=4`) + ilk konvolüsyon ve 9 tespit başı katmanında 16-bit karma hassasiyet (`output_feature_16bit_names_list`) uygulanmıştır. Kalibrasyon kümesi tüm 31 sınıfı ve 6 hava/ışık koşulunu kapsayan sızıntısız örneklerden oluşur.
- **Hızlandırıcıda / CPU'da çalışan kısım:** `uint8 → float` giriş dönüşümü (`Cast`), `CSPDarknet` omurgası, `YOLOXPAFPN` boyun katmanları, `YOLOXHead` konvolüsyonları ve kutu çözme/NMS (`TIDL_DetectionOutputLayer`) düğümlerinin tamamı ONNX Runtime `TIDLExecutionProvider` ile AM67A C7x/MMA hızlandırıcısında çalışır (`270/270` düğüm, `0` CPU fallback). Yeniden boyutlandırma (`preprocess_corner`), çıktı koordinat ölçekleme (`decode_outputs`), arka plan kalibrasyonu (`StaticBackgroundCalibrator`), `FODTracker`, `ICM-20948` SPI IMU ve gömülü Web FOD Radar sunucusu ARM CPU üzerinde çalışır.
- **Hazır model kullanıldıysa:** TI `edgeai-modelzoo` `yolox_s_lite` (Megvii YOLOX tabanlı, Apache-2.0 / BSD-3-Clause lisansı) FOD-A veri seti üzerinde yeniden eğitilmiştir.

## Sonuçlar

Ölçüm şeffaflığı adına **çevrimdışı toplu değerlendirme iş hacmi (`olcum/calistir.py`)** ile **gerçek zamanlı canlı kamera uçtan uca akış hızı (`infer.py --camera`)** ayrı ayrı raporlanmıştır. `engine.py` içindeki `fps` metriği tüm çalışma modlarında (Çift C7x, Tek C7x ve ARM CPU) aynı **duvar saati uçtan uca toplu iş hacmi (`N / wall_sec`: disk okuma + ön işleme + çıkarım + kutu çözme dahil)** formülüyle hesaplanır; saf `sess.run()` hızı ise ayrıca `ek_metrikler.cikarim_fps` alanında verilir.

### 1. Çevrimdışı Toplu Değerlendirme (`olcum/calistir.py` — 300 görsel, `test-seti/`, internetsiz)

Gerçek **T3 Gemstone O1 (`TI AM67A / J722S`, `t3-gem-o1-edgeai 11.0`, `SDK 11_00_00`)** donanım ölçümleri (`1` alt grafik, `270/270` düğüm C7x+MMA üzerinde, `0` CPU fallback, `DDR_SHARED_MEM: 16 alloc / 16 free / 0 open`):

| Model / Donanım Modu (T3 Gemstone O1) | 31-Sınıf `mAP@0.5` | 1-Sınıf FOD `AP@0.5` | `mAP@0.5:0.95` | `AR@100` | Toplu İş Hacmi (`N / wall_sec`) | Tek Kare Çıkarım ort / p95 (ms) | Saf C7x (`c7x_ort_ms`) | Toplam `calistir.py` Süresi |
|---|---|---|---|---|---|---|---|---|
| **Mevcut `YOLOX-s-lite v7` (`24` fiziksel sınıf, çoklu-FOD & zoom artırma) — Çift C7x+MMA** | **`0.6618`** | **`0.9676` (`%96.76`)** | **`0.5372`** | **`0.6150`** | **`103.2 FPS`** | **`17.7 / 19.7 ms`** | **`15.65 ms`** | **`11.84 sn`** |
| Önceki `YOLOX-s-lite v5` (`24` fiziksel saha sınıfı, `106` kare) — Çift C7x+MMA | `0.6689` | `0.9533` (`%95.33`) | `0.5341` | `0.6221` | `102.5 FPS` | `17.8 / 19.7 ms` | `15.67 ms` | `8.8 sn` |
| Önceki `YOLOX-s-lite v4` (`saha_v4`: 26 kare) — Çift C7x+MMA | `0.6697` | `0.9691` (`%96.91`) | `0.5417` | `0.6217` | `104.3 FPS` | `17.6 / 19.7 ms` | `15.67 ms` | `8.8 sn` |
| Önceki `YOLOX-s-lite v3` (`saha_v3`: 15 kare) — Çift C7x+MMA | `0.6714` | `0.9727` (`%97.27`) | `0.5375` | `0.6225` | `102.3 FPS` | `18.0 / 20.0 ms` | `16.03 ms` | `8.83 sn` |
| Önceki `YOLOX-s-lite v2` — Çift C7x+MMA (2K boş zemin negatifi) | `0.6661` | `0.9665` (`%96.65`) | `0.5375` | `0.6081` | `103.3 FPS` | `17.8 / 18.5 ms` | `15.92 ms` | `8.67 sn` |
| İlk `YOLOX-tiny-lite v1` — Çift C7x+MMA (Referans Baseline) | `0.6229` | — | `0.5176` | `0.5798` | `111.7 FPS` | `14.7 / 16.5 ms` | `12.42 ms` | `7.41 sn` |

- **Bağımsız Fiziksel Pist Doğrulaması (`saha_test_v5`, 27 taze 1080p kare + 8-cisimli çoklu pist testi — eğitimde HİÇ kullanılmamış):** `v4` modelinin `%26.1` (`6/23`) olan gerçek pist doğru sınıf oranı **`v7` ile `%87.0` (`20/23`, `3.33×` artış)** ve genel FOD yakalama oranı **`23/23` (`%100`)** seviyesine ulaşmış, `4/4` boş pist karesinde **`0` yanlış alarm (`%0`)** korunmuştur. Canlı 8 farklı nesne aynı anda pistteyken (`Pen`, `Bolt`, `BoltWasher`, `Pliers`, `Battery`, `Screwdriver`, `Cutter`, `Rock`) tek tam karede **`8/8` (`%100`)** tespit doğrulanmıştır.
- **Çift Seviyeli FOD Değerlendirmesi (Gerçek O1 Silikonu, `YOLOX-s-lite v7`):** 31 sınıf tek bir yabancı madde (FOD) kategorisinde birleştirilerek ölçüldüğünde gerçek O1 kartı üzerinde **`fod_ap_50 = 0.9676` (`%96.76`)**, `fod_ap_50_95 = 0.7628` (`v5: 0.7338`) ve `fod_ar_100 = 0.8153` (`v5: 0.7913`) elde edilmiştir.
- **Doğruluk ve hız kazanımı (`v1` → `v7`):** Gerçek O1 silikonunda 31 sınıflı `mAP@0.5` **`0.6229 → 0.6618` (`+0.0389`)**, `AR@100` **`0.5798 → 0.6150` (`+0.0352`)** ve toplu iş hacmi **`103.2 FPS`** (`15.65 ms` C7x) olarak ölçülmüş; canlı Web FOD Radar'da **CS2 Chams siluet görselleştirme (`Chams / Kutu` geçişi)**, dönüşümlü (`Round-Robin`) `c7x_2` dinamik hedef yakınlaştırma ve diskte kalıcı `bg_ref.npz` arka plan referansı sunulmuştur.
- **Emülatör–silikon bit eşitliği ve bellek güvenliği:** `edgeai-tidl-tools 11_00_06_00` (`0x20250429`) ile `270/270` düğüm C7x+MMA'ya aktarılmış (`0` CPU fallback, `DDR_SHARED_MEM: 16 alloc / 16 free / 0 open`) ve çevrimdışı `olcum/calistir.py` kurulumu ek PyPI indirmesi gerektirmeden **`2.3 sn`** içinde tamamlanmıştır.
- **Ayrıntılı Bilimsel Deney, Karışıklık Matrisi, Ablasyon ve Demo Senaryosu:** [docs/DENEY_RAPORU.md](docs/DENEY_RAPORU.md), [docs/DEMO_SENARYOSU.md](docs/DEMO_SENARYOSU.md), [training/run_false_alarm_test.py](training/run_false_alarm_test.py).

### 2. Gerçek Zamanlı Canlı Kamera Uçtan Uca Akış (`infer.py --camera`, T3 Gemstone O1)

Canlı kamera modunda fiziksel kamera hız sınırı (`25–30 FPS`), kamera çözünürlüğü/ISP, `c7x_2` dinamik hedef yakınlaştırma (`--dual-zoom`), `StaticBackgroundCalibrator`, `FODTracker`, `ICM-20948` IMU, HUD çizimi ve Web Radar MJPEG akışı birlikte çalışır:

| Canlı Kamera Kurulumu (O1, Çift C7x + Zoom + Web Radar) | Çözünürlük / Biçim | Uçtan Uca Canlı Akış (`FPS`) | NPU Kapasitesi | Toplam Kare Gecikmesi |
|---|---|---|---|---|
| **Logitech C310 USB** | `640×480 YUYV` | `~21.0 FPS` | `~36.5 FPS` | `~27.5 ms` |
| **Logitech C310 USB (HD)** | `1280×720 MJPG` | `~13.0 FPS` | `~13.4 FPS` | `~72.1 ms` |
| **RPi Camera v1.3 (`OV5647`, CSI0)** | `1920×1080 RAW10` + yazılımsal ISP | `~12.4–13.5 FPS` | `~13.2–15.0 FPS` | `~75.8 ms` (`C7x: 16.0 ms`) |

## Demo videosu

YouTube bağlantısı T3 Gemstone O1 kartı üzerinde canlı pist demosu çekildikten sonra eklenecektir (30–90 saniye, kesintisiz ve kurgusuz çekim).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. FOD-A veri setindeki zamansal veri sızıntısı video sekansı ayrıştırmasıyla giderilmiş, `YOLOX-s-lite` modeli küçük FOD nesneleri, sınıf dengesizliği ve siyah pist genellemesi için yeniden yapılandırılmış, `uint8` giriş ve ilk/başlık katmanları 16-bit karma hassasiyetle TI AM67A C7x/MMA hızlandırıcısına derlenmiş; ayrıca iki aşamalı FOD kalıcılık takibi, 3-kanal BGR arka plan kalibrasyonu, 3 katmanlı havacılık tehlike sınıflandırması ve Minimal OS uyumlu gömülü Web FOD Radar arayüzü geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Proje geliştirme sürecinde kod denetimi, veri sızıntısı analizi, çıkarım ve takip algoritması tasarımı ile dokümantasyon düzenlemelerinde yapay zekâ kodlama asistanlarından yararlanılmıştır.

## Takım ve lisans

- **Takım:** ergene-core
- **Takım Kaptanı:** TheChefMamii
- **Üyeler:** TheChefMamii, ervinnasiri-99, erenuzn5810
- **Danışman:** var
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - YOLOX / edgeai-mmdetection (`yolox_s_lite`, Megvii & Texas Instruments, Apache-2.0 / BSD-3-Clause)
  - FOD-A Dataset (UNO Aviation, Academic Research License, arXiv:2110.03072)
  - ONNX Runtime & TI TIDL (`TIDLExecutionProvider`, MIT / TI BSD)
  - OpenCV (Apache-2.0 / BSD-3-Clause)
  - NumPy (BSD-3-Clause)
