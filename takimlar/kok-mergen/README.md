# DecoyGuard-Edge

İHA elektro-optik (EO) kamera görüntülerinden gerçek hava savunma sistemleri ile savaş uçaklarını, ucuz şişme/ahşap maketlerden ve 2B boyalı pist silüetlerinden tamamen uçta (Edge AI) ayırt eden hedef doğrulama sistemi.

## Problem ve kullanım senaryosu

Modern harp sahasında düşük maliyetli şişme/ahşap hava savunma maketleri ve hava üslerindeki asfalta boyalı 2B savaş uçağı silüetleri, SİHA ve dolanan mühimmatların yüksek maliyetli akıllı mühimmatlarını boşa harcamasına yol açmaktadır. Karar verme sürecinin bulut veya yer istasyonu yerine doğrudan hava platformundaki uç donanımda (T3 Gemstone O1) çalışması; elektronik harp (karıştırma/jamming) altında haberleşme bağımsızlığı, düşük gecikme ve görev güvenliği açısından zorunludur. (Tanklar kapsam dışıdır; sistem yalnızca Hava Savunma Sistemleri ve Savaş Uçakları üzerine odaklanır.)

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S SoC, 4 TOPS C7x/MMA NPU)
- **Kamera:** USB UVC / MIPI CSI elektro-optik kamera (canlı demo modunda `--source 0`, test/ekran kaydında video/klasör kaynağı desteklenir)
- **Görüntü Çıkışı:** HDMI canlı HUD arayüzü (`REAL - ENGAGE` / `DECOY - DO NOT ENGAGE`, güven skoru, FPS/ms ve aktif sağlayıcı)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır.

```bash
# Kurulum (sistemdeki t3-onnxruntime korunarak yalnızca çıkarım bağımlılığı kurulur)
pip install -r takimlar/kok-mergen/requirements.txt

# Canlı kamera veya video ile demo çalıştırma
python3 takimlar/kok-mergen/src/canli_demo.py --source 0

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim kok-mergen
```

## Model

- **Mimari:** 3 katmanlı uç boru hattı:
  1. *Hedef Tespiti (opsiyonel 1. aşama):* YOLOv8-Nano ONNX (640×640, saf NumPy + OpenCV NMS)
  2. *Bağlam Duyarlı Maket Ayrıştırıcı (2. aşama):* TI AM67A NPU (`TIDLExecutionProvider`) ile %100 doğal uyumlu **ResNet18** (`Conv2d`, `BatchNorm2d`, `ReLU`, `MaxPool2d`, `GlobalAveragePooling`, `Add`, `Linear`), sabit `batch=1`, giriş `224×224`, %30 çevre payı (Context Padding), 4 sınıf (`real_sam`, `decoy_sam`, `real_jet`, `decoy_jet`)
  3. *2-Kare Paralaks Doğrulaması (3. aşama):* OpenCV ORB/AKAZE + RANSAC homografi ile gölgesiz havalarda 2B boyalı maket tespiti (`2D_FLAT_DECOY_SUSPECT` / `3D_STRUCTURE_CONFIRMED`)
- **Model biçimi:** ONNX (opset=12, sabit batch=1)
- **Model dosyaları:** `model/decoy_classifier.onnx` (50 MB altında olduğundan doğrudan `model/` klasöründe barındırılır)
- **Görev türü:** Çok sınıflı görüntü sınıflandırma (hedef doğrulama) + 2-kare geometrik paralaks doğrulaması
- **Başarım metriği ve gerekçesi:** `f1_macro` (ek metrikler: `accuracy` ve `decoy_recall`). 4 sınıf arasında dengeli ayrım başarımını ölçtüğü için ana metrik `f1_macro` seçilmiş; sahte makete mühimmat harcanmamasını doğrudan ölçmek için `decoy_recall` ek metrik olarak raporlanmıştır.
- **Eğitim verisi:** Kök-Mergen tarafından açık kaynaklı hava savunma ve savaş uçağı görsellerinden derlenen 4 sınıflı veri seti (`real_sam`, `decoy_sam`, `real_jet`, `decoy_jet`). `src/prepare_dataset.py` ile %30 çevre payı, kapalı/gölgesiz hava filtresi (overcast), yüksek irtifa çözünürlük düşürme/bulanıklık ve açısal artırma uygulanarak ~1.200+ dengeli eğitim örneğine genişletilir.
- **Test verisi:** `test-seti/goruntuler/<sinif_adi>/` ve `test-seti/siniflar.txt` biçimindedir. Eğitim (train) ve artırma (augmentation) aşamalarında hiç kullanılmayan ayrılmış doğrulama/test örneklerinden oluşur.
- **Eğitim süreci:** `src/train_classifier.py` ile transfer öğrenme (ImageNet ön ağırlıkları, AdamW, CosineAnnealingLR, label smoothing=0.05). En yüksek `f1_macro` ağırlığı `opset=12` ile `model/decoy_classifier.onnx` olarak dışa aktarılır.
- **Hızlandırıcıya derleme:** ONNXRuntime `TIDLExecutionProvider` ile TI Edge AI SDK 11.0 araç zinciri kullanılarak AM67A NPU (C7x/MMA) için derlenir (`model/decoy_classifier_tidl_artifacts/`). Derlenmiş artefaktlar yoksa motor otomatik olarak `CPUExecutionProvider` yedeğine düşer.
- **Hızlandırıcıda / CPU'da çalışan kısım:** ResNet18 omurgasındaki tüm `Conv2d`, `BatchNorm2d`, `ReLU`, `MaxPool2d`, `Add`, `GlobalAveragePooling` ve `Linear` katmanları NPU'da (`TIDLExecutionProvider`) çalışır. Görüntü ön işleme (%30 context padding, resize, normalizasyon), softmax sonrası karar mantığı, zamansal EMA yumuşatma ve 3. aşama OpenCV ORB+RANSAC paralaks hesabı CPU üzerinde çalışır.
- **Hazır model kullanıldıysa:** `torchvision` ResNet18 ImageNet1K_V1 ön ağırlıkları (BSD-3-Clause); isteğe bağlı 1. aşama YOLOv8-Nano (AGPL-3.0, Ultralytics).

## Sonuçlar

T3 Gemstone O1 (`o1-11`, `Ubuntu 22.04.5 LTS aarch64`, `t3-gem-o1-edgeai 11.0`) üzerinde resmi değerlendirme betiği (`sudo python3 olcum/calistir.py --takim kok-mergen`, internetsiz mod) ile 48 bağımsız test örneği (`test-seti/`) üzerinde elde edilen resmi sonuçlar (`sonuc.json`):

| Metrik | T3 Gemstone O1 (Resmi `calistir.py`) | Geliştirme PC (x86_64 CPU) |
|---|---|---|
| `f1_macro` (Ana metrik) | `0.8027` | `0.8027` |
| `accuracy` (ek metrik) | `0.8125` | `0.8125` |
| `decoy_recall` (ek metrik) | `0.8750` | `0.8750` |
| FPS | `2.68` | `78.73` |
| Gecikme ortalama / p95 (ms) | `373.50 / 392.06` | `12.70 / 15.75` |

Model boyutu `42.63 MB` (`model/decoy_classifier.onnx`, ResNet18, opset=12, sabit `batch=1`). Mevcut ölçüm `CPUExecutionProvider` (ARM64) üzerindedir; `src/inference.py` içinde `TIDLExecutionProvider` öncelikli, `CPUExecutionProvider` yedekli yapı hazırdır ve `model/decoy_classifier_tidl_artifacts/` derleme artefaktları eklendiğinde otomatik olarak AM67A NPU hızlandırmasına geçer.

## Demo videosu

T3 Gemstone O1 (`o1-05`) üzerinde kesintisiz canlı çalışma demo videosu:
- **YouTube:** [https://youtu.be/ts4uKkyemxc](https://youtu.be/ts4uKkyemxc)

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Proje iskeleti, ön işleme/eğitim/çıkarım kodlarının hızlandırılması ve şablon doğrulamasında kodlama asistanı (Antigravity / Gemini) kullanılmıştır.

## Takım ve lisans

- **Takım:** Kök-Mergen (`kok-mergen`)
- **Takım Kaptanı:** `@Yusuff38`
- **Üyeler:** `@Yusuff38` (2. üye GitHub kullanıcı adı teslim öncesi eklenecektir)
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** PyTorch & TorchVision (BSD-3-Clause), ONNXRuntime / t3-onnxruntime (MIT), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), Albumentations (MIT), scikit-learn (BSD-3-Clause).
