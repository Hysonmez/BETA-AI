# T3 Gemstone O1 — 20 Kelimeli Çift Elli Türk İşaret Dili (TİD) Hareket Tanıma

T3 Gemstone O1'in TI AM67A (J722S) 4 TOPS TIDL NPU hızlandırıcısı üzerinde tamamen internetsiz çalışan, 53 eklem tabanlı ve zaman-serili (hareket dizili) gerçek zamanlı Türk İşaret Dili (TİD) kelime tanıma sistemi.

## Problem ve kullanım senaryosu

İşitme engelli bireylerin hastane, okul, kamu kurumu ve günlük yaşam iletişiminde en büyük engellerden biri işaret dilinin anlık ve erişilebilir biçimde metne dönüştürülememesidir. Geleneksel statik (tek kare) el tanıma yaklaşımları hareketin başlangıç-bitiş dinamiğini kaçırırken, bulut tabanlı video modelleri hem internet bağımlılığı hem de yüksek gecikme ve kişisel görüntü mahremiyeti (KVKK) sorunları doğurur.

Bu proje, çıkarımın tamamını **T3 Gemstone O1 üzerinde (uçta / internetsiz)** gerçekleştirir:
- Kamera görüntüsünden yalnızca sayısal **53 eklem** (11 üst gövde/baş + 2×21 sağ/sol el) çıkarılır; ham görüntü hiçbir yere gönderilmez ve arayüzde varsayılan **Sadece İskelet** moduyla mahremiyet korunur.
- Hareket enerjisi kapısı (`MotionEndpointSegmenter`) ile işaretin başlangıç ve bitişi algılanır; zaman-tabanlı yeniden örnekleme (`T=32`) ve 244 boyutlu hareket öznitelikleriyle 1–2 saniyelik 20 temel TİD kelimesi yüksek doğrulukla sınıflandırılır.

## Donanım düzeneği

- **Geliştirme Kartı:** T3 Gemstone O1 (TI AM67A / J722S, 4× Cortex-A53 + C7x/MMA 4 TOPS TIDL NPU)
- **Kamera:** Logitech Brio 100 USB Web Kamerası (USB-A portu üzerinden bağlı, V4L2 `MJPG 640×480 @ 30 FPS`, `exposure_dynamic_framerate=0`)
- **Bağlantı & İzleme:** Kart internetsiz olarak tüm çıkarımı kendi üzerinde yapar; isteğe bağlı canlı web izleme arayüzü yerel USB-C Ethernet (`192.168.7.2:5000`) üzerinden sunulur.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır. Çıkarım ve değerlendirme için gereken tüm paketler (`numpy`, `opencv`, `onnxruntime` TIDL EP, `tflite-runtime`) ve `YOLOX-S-Pose` modeli referans ortamda hazır gelir; ek model indirme adımı yoktur (`model/` klasöründeki tüm dosyalar `< 4 MB` boyutundadır).

```bash
# Kurulum (referans ortamda ek bağımlılık gerektirmez; isteğe bağlı canlı web HUD için Flask==3.1.3)
pip install -r requirements.txt

# İsteğe bağlı canlı kamera + web arayüzünü O1 üzerinde çalıştırma (takım klasöründen)
sudo bash -c 'source /opt/t3-edgeai-env && PYTHONPATH=src python3 -u src/tid_v2/o1_deploy/o1_web_v2.py --backend npu --hand-engine npu_hands --hw-mode none --camera 0 --port 5000'

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı internetsiz çalıştırır)
sudo python3 olcum/calistir.py --takim deneyap-malatya
```

## Model

- **Mimari:** İki aşamalı uçtan uca 4-modelli boru hattı:
  1. **Üst Gövde & Baş Pozu:** `YOLOX-S-Pose` (`640×640`, COCO-17 → ilk 11 üst gövde/baş eklemi)
  2. **El Tespiti:** `palm_detection_lite` (`192×192`, 2016 SSD çapa + ağırlıklı NMS, 16-bit TIDL NPU)
  3. **El İskeleti:** `hand_landmark_lite` (`224×224`, döndürülmüş hizalı el ROI + 21 eklem + öz-takip, 16-bit TIDL NPU)
  4. **Zaman-Serisi İşaret Sınıflandırıcı:** Özel eğitilmiş **Multi-Scale Residual TCN** (`tid_v2_ms_tcn`, giriş `(1, 32, 1, 244)`, 263.572 parametre, `Conv2D(3×1 / 5×1) + ReLU + Add + MaxPool2D + GAP + Dense(128) + Softmax(20)`)
- **Model biçimi:** ONNX + TI AM67A TIDL derlenmiş 16-bit artifact (`palm_detection_lite`, `hand_landmark_lite`, `YOLOX-S-Pose`) ve TFLite (`tid_v2_float32.tflite` `1.02 MB`, `tid_v2_int8.tflite` `296.9 KB`)
- **Model dosyaları:** Tüm özel model ve 16-bit AM67A TIDL derleme dosyaları doğrudan `model/` klasöründedir (`tid_v2_float32.tflite`, `tid_v2_int8.tflite`, `labels.json`, `palm_detection_lite.onnx`, `palm_detection_onnx_artifacts/`, `hand_landmark_lite.onnx`, `hand_landmark_onnx_artifacts/`). `YOLOX-S-Pose`, `t3-gem-o1-edgeai 11.0` paketiyle `/opt/model_zoo/ONR-KD-7060-human-pose-yolox-s-640x640` yolunda hazır gelir.
- **Görev türü:** Zaman-serili çok sınıflı hareket / Türk İşaret Dili kelime sınıflandırma (20 sınıf: `ac`, `acil`, `anladim`, `bekle`, `bos_bekleme`, `doktor`, `evet`, `gunaydin`, `hayir`, `hos_geldiniz`, `iyi`, `kapat`, `lutfen`, `merhaba`, `nasilsin`, `ozur_dilerim`, `su`, `tesekkur`, `yardim`, `yemek`)
- **Başarım metriği ve gerekçesi:** **`macro_f1`** — 20 farklı işaret dili kelimesinde sınıf başına örnek sayıları hafifçe değiştiğinden (10–23 örnek/sınıf), Macro F1 tüm kelimelere eşit ağırlık verir ve nadir kelimelerdeki yanlış negatifleri gizlemez. Ek metrik olarak doğruluk (`accuracy`), Full-INT8 doğruluk/Macro F1 ve aşama bazlı NPU gecikmeleri de raporlanır.
- **Eğitim verisi:** Takım tarafından web kamerası ile toplanmış, yalnızca sayısal 53 eklem koordinatı içeren anonimleştirilmiş 340 onaylı hareket dizisi (20 sınıf, her biri ~1.8 sn). Ham kamera görüntüsü veya kişisel kimlik bilgisi saklanmaz; kayıtlar %80 eğitim (272 dizi) / %20 doğrulama-test (68 dizi) olarak `stratified` (tohum=42) ayrılmıştır.
- **Test verisi:** `test-seti/` klasöründe eğitim ve veri artırma aşamasına **hiç girmemiş** ayrılmış 68 adet anonimleştirilmiş `.npz` hareket dizisi (`ornekler/test_0001.npz` – `test_0068.npz`), `siniflar.txt` ve `etiketler.csv` bulunur. Her dosya yalnız 53 eklemli normalize sayısal dizi ve zaman damgalarından oluşur (`signer_id: "signer_01"`).
- **Eğitim süreci:** PC üzerinde TensorFlow/Keras ile `training/train_and_export.py` kullanılarak eğitildi (`--sources webcam --epochs 120 --batch-size 32 --aug-factor 10`, erken durdurma 53. epoch, ~110 sn). Ham 272 eğitim dizisi fiziksel tutarlı veri artırmayla (düzlem içi döndürme ±10°, ölçekleme, zaman bükme, düşük-FPS seyreltme, O1 YOLOX-S-Pose kol/bilek kaybı ve tek-el dayanıklılık simülasyonu) 2.992 diziye çıkarıldı.
- **Hızlandırıcıya derleme:** `training/compile_tid_v2_npu_colab.ipynb` ile `edgeai-tidl-tools 11_00_06_00` (`SOC=am67a`, `TIDL_NET_VERSION=0x20250429`, `tensor_bits=16`, `quantization_scale_type=0`, `ti_internal_nc_flag=83886080`) kullanılarak derlendi.
  - `palm_detection_lite` içindeki 26 adet 4B `PReLU` katmanı TIDL'de katsayı uyumsuzluğu ürettiği için matematiksel eşdeğeri `BatchNorm(-1) + ReLU + BatchNorm(-alpha) + Add` (`max_diff < 1e-4`), 3 adet kanal-ekseni `Pad` katmanı ise `1×1 Conv` ile yeniden yazılarak **tek alt-grafa (`227/227` düğüm = %100 NPU)** indirildi.
  - `hand_landmark_lite`, `max_num_subgraphs=1` ile **90/97 düğüm 16-bit NPU** olacak şekilde derlendi ve O1 donanımında float32 CPU referansına karşı ortalama **`0.10 piksel`** eklem hatası doğrulandı.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - **TIDL C7x/MMA NPU'da çalışanlar:** `YOLOX-S-Pose` (274/274 düğüm, %100 NPU), `palm_detection_lite` (227/227 düğüm, %100 16-bit NPU), `hand_landmark_lite` gövdesi (90/97 düğüm, %92.8 16-bit NPU).
  - **ARM Cortex-A53 CPU'da kalanlar:** `hand_landmark_lite` son 6 çıkış başlığı katmanı (reshape/dense, < 1 ms), hafif ön/son işleme (letterbox, NMS, affine el kırpımı, 244 öznitelik çıkarımı) ve hareket bitiminde yalnızca 1 kez çalışan 297 KB'lık `tid_v2_ms_tcn` TFLite sınıflandırıcı (~5 ms).
- **Hazır model kullanıldıysa:**
  - `YOLOX-S-Pose` (`ONR-KD-7060-human-pose-yolox-s-640x640`): Texas Instruments Edge AI Model Zoo, BSD-3-Clause / Apache-2.0.
  - `palm_detection_lite` ve `hand_landmark_lite`: Google MediaPipe Hands (`mediapipe==0.10.18`), Apache-2.0.
  - `tid_v2_ms_tcn` (20 sınıflı TİD hareket sınıflandırıcısı): Takım tarafından sıfırdan tasarlanıp eğitilmiştir.

## Sonuçlar

`sudo python3 olcum/calistir.py --takim deneyap-malatya` ile `test-seti/` (68 ayrılmış örnek) ve T3 Gemstone O1 donanımı üzerinde internetsiz elde edilen gerçek sonuçlar (`sonuc.json`, kurulum `0.37 sn`, çalıştırma `21.18 sn`, `durum: basarili`):

| | Değer |
|---|---|
| `macro_f1` (Float32 / Full-INT8) | 0.9543 / 0.9543 |
| Doğruluk (`accuracy`, 68 örnek) | %95.59 (65/68) |
| FPS (Uçtan Uca 3-Model TIDL NPU + Ön İşleme) | 8.54 FPS |
| Gecikme ortalama / p95 (ms) | 117.07 / 119.39 ms |

**Aşama Bazlı Gerçek O1 Donanım Ölçümleri & Hızlandırıcı / CPU Karşılaştırması (`npu_model_sayisi: 3`):**
- `YOLOX-S-Pose` (NPU, `274/274` düğüm): **`55.50 ms`** (letterbox ön işleme dahil; saf NPU `43.5 ms`)
- `palm_detection_lite` (16-bit NPU, `227/227` düğüm): CPU `280 ms` → 16-bit TIDL NPU **`43.89 ms`** (ön işleme dahil; saf NPU `39.8 ms`, **~7× hızlanma**)
- `hand_landmark_lite` (16-bit NPU, `90/97` düğüm): CPU `221 ms` → 16-bit TIDL NPU **`30.64 ms`** (affine döndürmeli kırpım dahil; saf NPU `23.6 ms`, **~9.4× hızlanma**; float32 CPU referansına karşı ortalama eklem farkı yalnızca **`0.10 px`**, el varlık skoru farkı **`0.0001`**)
- `tid_v2_ms_tcn` (TFLite CPU): Float32 **`4.56 ms`**, Full-INT8 **`1.78 ms`** (`296.9 KB`, **`%95.59`** doğrulukta **`0.00%`** nicemleme kaybı)
- C7x DSP bellek temizliği: `DDR_SHARED_MEM: 22 alloc / 22 free / 0 open` (sıfır bellek sızıntısı).

## Demo videosu

Canlı çalışma videosu (T3 Gemstone O1 + USB kamera, internetsiz gerçek zamanlı 20 kelimeli TİD tanıma):
https://youtu.be/bZBQrJS7_0s

Videoda kart düzeneği, USB kamera bağlantısı ve 53 eklemli canlı iskelet takibiyle yeni/canlı el hareketlerinin gerçek zamanlı sınıflandırılması kesintisiz olarak gösterilmektedir; `test-seti/` altındaki sayısal test örneklerinin model eğitiminde kullanılmadığı ve canlı yeni hareketlerde de yüksek doğruluk sağlandığı doğrulanmaktadır.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. T3 Gemstone O1 donanımına özel 53 eklemli çift-elli zaman-serisi öznitelik mimarisi (`244` boyut, omuz-ölçekli ve FPS-bağımsız), 20 kelimeli anonim TİD hareket veri seti, O1 YOLOX-S-Pose alan-kaymasına dayanıklı Multi-Scale Residual TCN eğitimi, MediaPipe el modellerinin `PReLU → BN+ReLU+Add` ve `Pad → Conv1x1` dönüşümleriyle AM67A 16-bit TIDL NPU'ya tek alt-grafta derlenmesi ve internetsiz gerçek zamanlı çıkarım/web arayüzü yarışma sürecinde uçtan uca geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde yazılım mimarisi, TIDL ONNX graf dönüştürme (`PReLU`/`Pad` uyarlamaları), birim testleri ve dokümantasyon düzenlemeleri için Google Antigravity (Gemini) kodlama asistanı kullanılmıştır. Tüm veri toplama, donanım kurulumu, O1 üzerinde canlı testler ve doğrulamalar takım tarafından gerçekleştirilmiştir.

## Takım ve lisans

- **Takım:** Deneyap Malatya (`deneyap-malatya`)
- **Takım Kaptanı:** `@hakanbecer`
- **Üyeler:** `@hakanbecer`
- **Danışman:** var
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Google MediaPipe Hands (`palm_detection_lite`, `hand_landmark_lite`) — https://github.com/google-ai-edge/mediapipe — Apache-2.0
  - TI Edge AI Model Zoo (`ONR-KD-7060-human-pose-yolox-s-640x640`) & `edgeai-tidl-tools` — https://github.com/TexasInstruments/edgeai-tidl-tools — BSD-3-Clause / Apache-2.0
  - ONNX Runtime (`t3-onnxruntime 1.15.0`) — https://github.com/microsoft/onnxruntime — MIT
  - TensorFlow / TFLite Runtime (`2.12.0`) — https://github.com/tensorflow/tensorflow — Apache-2.0
  - OpenCV (`4.5.4`) — https://opencv.org — Apache-2.0
  - NumPy (`1.26.4`) — https://numpy.org — BSD-3-Clause
  - Flask (`3.1.3`, isteğe bağlı web arayüzü) — https://flask.palletsprojects.com — BSD-3-Clause
