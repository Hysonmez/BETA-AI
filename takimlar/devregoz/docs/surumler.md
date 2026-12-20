# Teknolojiler ve sürümler

Projede kullanılan bütün araçlar ve sürümleri. Sürümler çalışan sistemlerden okundu.

## Kart (teslim edilen uygulama)

| Katman | Teknoloji | Sürüm | Kullanım |
|---|---|---|---|
| Donanım | T3 Gemstone O1, TI AM67A | - | 4× Cortex-A53, 2× C7x/MMA (biri kullanılır) |
| İşletim sistemi | T3 Gemstone OS Minimal, Ubuntu 22.04 | v2026.1, çekirdek 6.12.24-ti | resmî referans imaj |
| Edge AI paketi | t3-gem-o1-edgeai, arm-tidl-j722s | 11.0-3, 11.0.0-2 | TIDL çalışma ortamı |
| Çıkarım | ONNX Runtime, TIDL sağlayıcısı (t3-onnxruntime) | 1.15.0-3 | modeli C7x/MMA'da çalıştırır |
| Dil | Python | 3.10.12 | uygulamanın tamamı |
| Dizi ve görüntü | NumPy, OpenCV | 1.26.4, 4.5.4 | ön işleme, çizim, JPEG |
| Kamera | GStreamer, V4L2, uvcvideo | 1.22.12, çekirdekle aynı | MJPEG yakalama |
| Sunucu | Python standart kütüphanesi (`http.server`) | 3.10.12 | sayfa, MJPEG, JSON |
| Arayüz | HTML, CSS, JavaScript | tek dosya | dış kütüphane ve yazı tipi yok |
| Kabuk | Bash | - | kurulum ve test betikleri |

Uygulama için ek pip paketi kurulmaz.

## Eğitim

| Teknoloji | Sürüm |
|---|---|
| edgeai-tensorlab (edgeai-mmdetection) | r11.0, `3f9aabcea8703af7a133042cc760d9496618efae` |
| MMEngine, MMCV | 0.10.7, 2.2.0 |
| PyTorch, V1-V3 | 2.4.0 (işlemci) |
| PyTorch, V4 | 2.7.1, CUDA 12.8 |
| ONNX | 1.14.0 |
| Donanım | Ryzen 7 7800X3D, 32 GB bellek, RTX 5070 Ti |

## Derleme

| Teknoloji | Sürüm |
|---|---|
| edgeai-tidl-tools | 11_00_06_00, `95ba2c7ec62bbedeb637d7a5c0273fcede21cac9` |
| C7x sürüm ayarı | `c7x_firmware_version=11_00_00_00` |
| Üretilen ağ başlığı | `0x20250429`, uygulama açılışta denetler |

## Geliştirme ve denetim

| Teknoloji | Sürüm | Kullanım |
|---|---|---|
| Windows 11, WSL2 Ubuntu 24.04, Docker | Docker 29.10.1 | eğitim ve derleme ortamlarını ayırmak |
| Ruff | 0.11.12 | kod denetimi |
| unittest | Python ile gelir | 80 test |
| pycocotools | `training/requirements-audit.txt` | mAP hesabının karşılaştırılması |
