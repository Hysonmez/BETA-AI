# Model Dosyaları

Bu klasör T3 Gemstone O1 (`TI AM67A`) için derlenmiş **`YOLOX-s-lite v5` (`24` fiziksel FOD sınıfı)** FOD tespit modelini ve TIDL artifact dosyalarını içerir.

## Dosya Yapısı

- `model.onnx` — Eğitilmiş `YOLOX-s-lite v3` ONNX modeli (`416×416` BGR `uint8` giriş → dahili `Cast` ile tam-graf C7x aktarımı, ~34 MB)
- `model.prototxt` — TIDL Meta-Arch 6 tespit başı tanımı (`confidence_threshold: 0.01`, `nms_threshold: 0.65`, `top_k: 500`, `keep_top_k: 200`)
- `artifacts/` — TI AM67A (`11_00_06_00`, `c7x_firmware_version=11_00_00_00`, başlık imzası `0x20250429`) için derlenmiş INT8 + 16-bit karma hassasiyet TIDL alt grafik dosyaları (`270/270` düğüm, `1` alt grafik, `0` CPU fallback, ~11 MB)
- `siniflar.txt` — 31 FOD sınıf adı (`test-seti/siniflar.txt` ile birebir aynı sıra)
- `SHA256SUMS` — Tüm model ve artifact dosyalarının bütünlük özetleri

## Teknik Özellikler

- **Giriş formatı:** `416×416` BGR (`uint8 [0, 255]`, sol-üst köşe hizalı letterbox, dolgu `114`)
- **Çıkarım motoru:** `onnxruntime` + `TIDLExecutionProvider` (Çift C7x DSP / MMA hızlandırıcı, 4 TOPS)
- **Sınıf sayısı:** 31 (FOD-A v2.1 + 2.000 sızıntısız boş zemin negatifi + `saha_dataset_v3` gerçek 1080p pist ince ayarı)
- **Niceleme:** INT8 per-channel PTQ (`quantization_scale_type=4`) + ilk konvolüsyon ve 9 tespit başı katmanında (`1, 165, 166, 164, 179, 180, 178, 192, 193, 191`) 16-bit karma hassasiyet
- **Gerçek T3 Gemstone O1 Silikon Sonucu (`degerlendir.sh` / `olcum/calistir.py`, 300 test görüntüsü, internetsiz):**
  - **31-Sınıf:** `mAP@0.5 = 0.6689` (`mAP@0.5:0.95 = 0.5341`, `AR@100 = 0.6221`)
  - **1-Sınıf FOD Konumlandırma:** **`fod_ap_50 = 0.9533` (`%95.33`)** (`fod_ap_50_95 = 0.7338`, `fod_ar_100 = 0.7913`)
  - **Bağımsız Fiziksel Pist Testi (`27` taze 1080p kare, 0 eğitim sızıntısı):** **`19/23` (`%82.6`)** doğru sınıf (`v4: %26.1`), **`0/4` (`%0`)** boş pist yanlış alarmı.
  - **Hız & Bellek:** **`102.5 FPS`** (uçtan uca toplu iş hacmi), ortalama **`17.8 ms`** (`p95: 19.7 ms`), saf C7x **`15.67 ms`**, `270/270` C7x, `0` CPU fallback, `DDR_SHARED_MEM: 16 alloc / 16 free / 0 open`.
- **CPU FP32 Referans (`use_tidl=False`):** `31-sınıf mAP@0.5 = 0.6703` (`AP_s = 0.300`, `1-sınıf FOD AP@0.5 = 0.9476`).
