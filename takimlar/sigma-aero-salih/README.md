# Gerçek Zamanlı Karanlıkta Görüntü İyileştirme (Curve-Denoise v4 — C7x NPU)

T3 Gemstone O1 (TI AM67A / J722S) C7x NPU hızlandırıcısı üzerinde düşük ışıklı kamera görüntülerini gerçek zamanlı (~21 FPS) olarak aydınlatıp gürültüden arındıran, tamamen çevrimdışı çalışan uç yapay zekâ uygulaması.

## Problem ve kullanım senaryosu

Düşük ışıklı iç ve dış mekânlarda (gece gözetleme, arama-kurtarma, otonom İHA/kara aracı görüş sistemleri ve karanlık ortam denetimi) standart USB kameralar yüksek karanlık, renk bozulması ve sensör gürültüsü nedeniyle düşük bilgi içeren görüntüler üretir. Görüntülerin bulut sunuculara gönderilmesi yüksek gecikme, bant genişliği kısıtı, bağlantı kopma riski ve veri gizliliği sorunlarına yol açar.

İyileştirme modelinin doğrudan T3 Gemstone O1 kartındaki **C7x NPU** üzerinde uçta (edge) çalıştırılması; internet bağlantısı gerektirmeden, düşük güç tüketimiyle ve gerçek zamanlı (~47–50 ms/kare, ~20–21 FPS) temiz görüntü elde edilmesini sağlar.

## Donanım düzeneği

- **Geliştirme Kartı:** T3 Gemstone O1 (Texas Instruments AM67A / J722S SoC, 4× ARM Cortex-A53 CPU + C7x MMA NPU hızlandırıcı)
- **Görüntü Sensörü:** UVC USB Webcam — Logitech `046d:0825` (USB üzerinden bağlı, Linux V4L2 `/dev/video2` Video Capture düğümü, yerel `320×240` `YUYV` 4:2:2 formatı, düşük gecikme için `CAP_PROP_BUFFERSIZE=1`)
- **Çalışma Modu:** Monitörsüz (headless) ortamda eşzamanlı MP4 video kaydı (`640×240`, yan yana ham giriş / NPU çıktısı) ve yerel ağ üzerinden MJPEG HTTP canlı önizleme (`0.0.0.0:8080`)

## Kurulum ve çalıştırma

Referans ortam: **T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04)** + **t3-gem-o1-edgeai 11.0** (`arm-tidl-j722s 11.0.0`, `t3-onnxruntime 1.15.0`, `numpy 1.26.4`, `opencv 4.5.4`).

Çıkarım için gereken tüm Python ve sistem paketleri referans ortamda hazır geldiğinden ek `pip` veya `apt` kurulumu gerekmez; derlenmiş TIDL NPU ikili dosyaları (`model/artifacts_v4/`, toplam `3.3 MB`) ve ONNX modeli (`model/curve_denoise_v4_240x320.onnx`, `982 KB`) doğrudan repoda yer alır. Kurulum tamamlandıktan sonra uygulama tamamen **internet bağlantısı olmadan** çalışır.

```bash
# 1. Bağımlılık kontrolü (referans ortamda ek paket gerekmez)
pip install -r takimlar/sigma-aero-salih/requirements.txt

# 2. test-seti/ üzerinde resmî çevrimdışı değerlendirme (repo kök dizininden, önerilen)
sudo python3 olcum/calistir.py --takim sigma-aero-salih

# Alternatif: değerlendirme betiğini doğrudan çalıştırma (internet gerekmez)
sudo ./takimlar/sigma-aero-salih/degerlendir.sh

# 3. Canlı USB kamera demosu — monitörsüz kayıt + MJPEG canlı yayın (0.0.0.0:8080)
sudo python3 takimlar/sigma-aero-salih/src/demo_kayit.py \
  --device /dev/video2 \
  --output demo_npu.mp4 \
  --port 8080
# Güvenli durdurma (MP4 dosyasını bozmadan kapatır): sudo kill -INT <PID>

# Alternatif: monitör bağlı ortamda pencere içi canlı demo
sudo python3 takimlar/sigma-aero-salih/src/canli_demo.py --camera 2
```

> **Not:** T3 Gemstone O1 üzerinde TIDL hızlandırıcısı `/dev/mem` ve DMA heap erişimi gerektirdiğinden NPU çalıştırma komutları `sudo` ile çalıştırılmalıdır.

## Model

- **Mimari:** **Curve-Denoise v4** (`246.237` parametre, giriş/çıkış boyutu `1×3×240×320` RGB float32 `[0, 1]`). İki aşamalı hibrit düşük ışık iyileştirme mimarisidir:
  1. *Eğri Tahmin ve 6-Yinelemeli Işık Artırma Bloğu:* 6 konvolüsyonel başlık (`curve_heads.0..5`) piksel-başına eğri katsayıları tahmin eder ve 6 ardışık eğri yinelemesiyle karanlık bölgeleri dinamik olarak aydınlatır.
  2. *SE-Dikkatli (Squeeze-and-Excitation) U-Net Gürültü Giderme Bloğu:* Aydınlatılmış görüntü ile ham girişi birleştirerek düşük ışık sensör gürültüsünü ve renk sapmalarını gideren kodlayıcı-çözücü blok, kanal dikkat mekanizması (`AveragePool(2×2) → GlobalAveragePool → Sigmoid → Mul`) ve artık bağlantı (`/Add_6`).
  Geliştirme sürecinde ayrıca `v1` (Zero-DCE++, `11.299` parametre) ve `v2` (U-Net Denoise, `273.635` parametre) modelleri de eğitilip T3 Gemstone O1 üzerinde kıyaslanmış; yüksek görüntü kalitesi (PSNR) ile gerçek zamanlı NPU hızı arasındaki en iyi dengeyi sağladığı için **Curve-Denoise v4 (8-bit NPU)** nihai model olarak seçilmiştir.
- **Model biçimi:** ONNX (Opset 13) + TI TIDL 8-bit derlenmiş C7x ikili alt grafikleri (`0x20250429` ağ başlığı)
- **Model dosyaları:** Doğrudan repoda barındırılmaktadır (toplam ~`4.3 MB`, GitHub dosya sınırının çok altında olduğundan harici indirme gerekmez):
  - `model/curve_denoise_v4_240x320.onnx` (`982 KB`)
  - `model/artifacts_v4/` (`3.3 MB`: `subgraph_0_tidl_net.bin`, `subgraph_0_tidl_io_1.bin`, `subgraph_1_tidl_net.bin`, `subgraph_1_tidl_io_1.bin`, `allowedNode.txt`, `onnxrtMetaData.txt`)
- **Görev türü:** Düşük ışıkta görüntü iyileştirme ve gürültü giderme (Low-Light Image Enhancement & Denoising)
- **Başarım metriği ve gerekçesi:**
  - *Birincil metrik:* **PSNR (Peak Signal-to-Noise Ratio, dB)** — Düşük ışık iyileştirmede piksel düzeyindeki parlaklık ve renk doğruluğunu referans (ground-truth) normal ışık görüntüsüne karşı nesnel olarak ölçer; LOL literatüründe standart birincil ölçüttür.
  - *İkincil kalite metriği:* **SSIM (Structural Similarity Index)** — Yalnızca piksel hatasını değil, kenar/doku korunumunu, kontrastı ve algısal yapısal benzerliği ölçerek aşırı yumuşatma veya gürültü kalıntılarını yakalar.
  - *Uç cihaz performans metrikleri:* **FPS** ile **ortalama ve p95 gecikme (ms)** — Gerçek zamanlı kamera akışına uygunluğu ve kare sürelerindeki kararlılığı doğrular.
- **Eğitim verisi:** **LOL (Low-Light) Dataset — `our485` bölümü** (Wei et al., BMVC 2018; kaynak: [Kaggle — soumikrakshit/lol-dataset](https://www.kaggle.com/datasets/soumikrakshit/lol-dataset)).
  - *Boyut ve içerik:* 485 adet eşleşmiş düşük/normal ışık RGB görüntüsü (`400×600` PNG; ev, ofis, koridor, mobilya ve nesnelerden oluşan doğal iç mekân sahneleri).
  - *Eşleştirme yöntemi:* Aynı sabit sahnede kamera pozlama süresi ve ISO ayarları değiştirilerek fiziksel olarak yakalanmış gerçek (sentetik olmayan) düşük-ışık / normal-ışık çiftleri.
  - *Lisans:* Akademik ve araştırma amaçlı açık veri seti (Wei et al., BMVC 2018).
- **Test verisi:** `test-seti/` klasöründe LOL Dataset'in resmî **`eval15`** bölümü (`test-seti/low/` ve `test-seti/high/` altında 15 adet eşleşmiş `400×600` PNG görüntü çifti) yer almaktadır. Eğitimde kullanılan `our485` görüntülerinden tamamen ayrıktır ve hiçbir kişisel veri içermez.
- **Eğitim süreci:** PyTorch üzerinde GPU destekli ortamda `our485` eğitim setiyle sıfırdan eğitilmiştir (`240×320` çözünürlük, Adam optimizasyonu, CosineAnnealingLR öğrenme oranı çizelgesi, L1 + yapısal/düzgünlük kaybı). İlk aşama Zero-DCE++ referans eğitim betiği [`training/egit_v1.py`](training/egit_v1.py) dosyasında yer almaktadır; aynı veri hattı ve değerlendirme protokolü `v2` ve `v4` sürümlerinde de korunmuştur.
- **Hızlandırıcıya derleme ve mühendislik bulguları:**
  - *`0x20250429` Firmware / Sürüm Uyumu:* T3 Gemstone O1 kartındaki `arm-tidl-j722s 11.0.0` çalışma zamanı derlenmiş `.bin` alt grafiklerinin başında `0x20250429` ağ sürüm başlığını beklemektedir. Daha yeni `tidl_tools 11_00_08_00` araç seti `0x20250630` başlığı ürettiği için kart tarafından reddedilmiş; uyumlu `tidl_tools 11_00_06_00` (`TIDL_TOOLS_PATH`) ile derlenerek `0x20250429` başlığı ve tam kart uyumu sağlanmıştır.
  - *GlobalAveragePool Ayrıştırması ([`src/fix_v4.py`](src/fix_v4.py)):* SE dikkat bloğundaki `GlobalAveragePool` katmanı TIDL donanım kısıtlarına uyumlu hale getirilmek üzere `AveragePool(2×2, stride=2) + GlobalAveragePool` şeklinde eşdeğer iki adıma ayrıştırılmıştır.
  - *C7x MSMC In-Place Bellek Bozulması Tespiti ve Çözümü ([`src/derle_tidl.py`](src/derle_tidl.py)):* Çok yinelemeli eğri bloğunun tamamı NPU'ya verildiğinde kartta ilk karede C7x çekirdek kilitlenmesi gözlemlenmiştir. Mikro-modeller ve ikili arama (1, 2, 4 yineleme) ile yapılan donanım teşhisinde; SE bloğu (`3.04 ms`), tekil `Tanh`/`Mul`/`Conv` ve tek eğri yinelemesinin (`5.5 ms`) sorunsuz çalıştığı, ancak 2+ yinelemede `TIDL_BatchNormLayer (Tanh)` ve `TIDL_EltWiseLayer` arasındaki **in-place MSMC bellek çakışmasının** 2 yinelemede deterministik olmayan çıktılara, 4+ yinelemede ise C7x kilitlenmesine yol açtığı kanıtlanmıştır. `deny_list="Tanh,Sub,Clip"` ve `deny_list:layer_name` ile yalnızca eğri yineleme `Mul`/`Add` katmanları CPU'ya ayrılmış (`accuracy_level=1`, 8-bit nicemleme, 5 kalibrasyon karesi), böylece hem sıfır donma hem de yüksek PSNR elde edilmiştir.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - **C7x NPU (`TIDLExecutionProvider`):** Toplam 95 çalışma düğümünden **63 düğüm (%66.3 — ağın neredeyse tüm MAC/hesaplama yükü)** 2 alt grafik halinde NPU üzerinde çalışır:
    - `subgraph_0` (19 düğüm): Eğri tahmin gövdesi ve 6× `curve_heads` konvolüsyonları.
    - `subgraph_1` (44 düğüm): SE-dikkatli U-Net gürültü giderme kodlayıcı-çözücüsü (`Conv`, `Relu`, `Resize`, `Concat`, `AveragePool`, `GlobalAveragePool`, `Sigmoid`, `/se/Mul`, `/Add_6`).
  - **ARM Cortex-A53 CPU (`CPUExecutionProvider`, FP32):** Kalan **32 hafif eleman-bazlı düğüm** (6×`Tanh`, 6×`Sub`, 12×eğri `Mul`, 6×eğri `Add`, 2×`Clip`).
- **Hazır model kullanıldıysa:** Hazır model ağırlığı kullanılmamıştır; tüm modeller sıfırdan eğitilmiştir.

## Sonuçlar

![Örnek Çıktılar](docs/ornek_sonuc.png)

T3 Gemstone O1 kartında `olcum/calistir.py --takim sigma-aero-salih` ile internet bağlantısı olmadan (`unshare --net`) `test-seti/` (LOL `eval15`, 15 görüntü, başlangıç ham PSNR: `7.79 dB`) üzerinde elde edilen **nihai model (`v4 8-bit C7x NPU`)** sonuçları:

| Metrik | Değer |
|---|---|
| PSNR (dB) | **20.7068** (Başlangıç: `7.79 dB`, Kazanç: **+12.9168 dB**) |
| SSIM | **0.7703** |
| FPS (C7x NPU) | **20.92** |
| Gecikme ortalama / p95 (ms) | **47.81 / 55.70** |

### Gerçek T3 Gemstone O1 Karşılaştırma Tablosu (LOL `eval15`, 15 Görüntü)

| Model / Çalışma Modu | Nicemleme | PSNR (dB) | PSNR Kazancı | SSIM | Hız (FPS) | Ort. Gecikme (ms) | CPU'ya Göre Hızlanma |
|---|---|---:|---:|---:|---:|---:|---:|
| **Curve-Denoise v4 — C7x NPU (Nihai)** | **8-bit (INT8)** | **20.71** | **+12.92 dB** | **0.7703** | **20.92** | **47.81** | **18.2×** |
| Curve-Denoise v4 — C7x NPU | 16-bit (INT16) | 21.02 | +13.23 dB | 0.7764 | 14.94 | 66.92 | 13.0× |
| Curve-Denoise v4 — Yalnız ARM CPU | FP32 | 21.86 | +14.08 dB | 0.7894 | 1.15 | 870.95 | 1.0× |
| U-Net Denoise v2 — C7x NPU | 8-bit (INT8) | 18.42 | +10.63 dB | 0.7886 | 66.35 | 15.07 | 29.9× |
| U-Net Denoise v2 — Yalnız ARM CPU | FP32 | 18.36 | +10.57 dB | 0.7924 | 2.22 | 450.66 | 1.0× |

**Karşılaştırma analizi:**
- **Hız kazanımı:** Nihai `v4` modeli C7x NPU üzerinde yalnızca ARM CPU'ya kıyasla **~18× daha hızlı** çalışmakta (`870.95 ms → ~48 ms`, `1.15 FPS → ~20–21 FPS`), gerçek zamanlı kamera akışına doğrudan olanak tanımaktadır.
- **Doğruluk–hız dengesi:** 8-bit NPU nicemlemesi FP32 CPU referansına kıyasla yalnızca `~1.15 dB` PSNR farkıyla `18×` hızlanma sağlar; 16-bit NPU `+0.31 dB` ek PSNR karşılığında hızı `14.94 FPS`'e düşürür. `v2` modeli `66.35 FPS` ile çok hızlı olsa da karanlık aydınlatmada `v4`'ün `2.29 dB` gerisinde kaldığı için nihai teslimde **v4 8-bit C7x NPU** tercih edilmiştir.
- **Canlı kamera doğrulaması:** T3 Gemstone O1 üzerinde Logitech UVC kamera (`/dev/video2`, `320×240 YUYV`) ile yapılan canlı NPU testinde (`src/demo_kayit.py`) ortalama `46.0–47.2 ms` (`21.2–21.7 FPS`) çıkarım süresi ve dengeli parlaklık artışı (`L: 116.9 → 172.9`) doğrulanmıştır.

## Demo videosu

- **Canlı Çalışma Demosu (YouTube):** https://www.youtube.com/watch?v=Fq-3SdmRGDA

Fiziksel T3 Gemstone O1 kartı ve USB kamera düzeneği ile `src/demo_kayit.py` üzerinden C7x NPU'da (v4 8-bit) gerçek zamanlı ve çevrimdışı çalışan kesintisiz canlı gösterim videosudur.

## Bu yarışmadaki katkı

Proje bu yarışma için sıfırdan geliştirilmiştir: düşük ışık iyileştirme modellerinin (`v1`, `v2`, `v4`) tasarımı ve eğitimi, T3 Gemstone O1 C7x NPU'ya uyarlama (firmware sürüm uyumu `0x20250429`, `GlobalAveragePool` ayrıştırması, C7x MSMC in-place bellek bozulmasının teşhisi ve hibrit NPU/CPU katman ayrımı), çevrimdışı değerlendirme hattı ve monitörsüz canlı kamera MJPEG/MP4 demo uygulamasının tamamı yarışma kapsamında hazırlanmıştır.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde kod yazımı, TIDL C7x NPU kilitlenme hata ayıklaması (mikro-model analizi ve katman ayrımı), canlı MJPEG/MP4 demo betiğinin geliştirilmesi ve dokümantasyonun düzenlenmesi aşamalarında Google Gemini tabanlı yapay zekâ kodlama asistanından (Antigravity) yararlanılmıştır. Tüm derleme, donanım testleri ve ölçümler doğrudan fiziksel T3 Gemstone O1 kartı üzerinde doğrulanmıştır.

## Takım ve lisans

- **Takım:** sigma-aero-salih
- **Takım Kaptanı:** @SalihBuluttt
- **Üyeler:** @SalihBuluttt
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - **LOL (Low-Light) Dataset** — Wei et al., BMVC 2018 ([Kaggle](https://www.kaggle.com/datasets/soumikrakshit/lol-dataset)) — Akademik / Araştırma Kullanımı
  - **TI Edge AI SDK / TIDL Tools (`arm-tidl-j722s 11.0.0`, `tidl_tools 11_00_06_00`)** — Texas Instruments — TI Commercial / BSD-3-Clause
  - **ONNX Runtime (`t3-onnxruntime 1.15.0`)** — Microsoft / Texas Instruments — MIT License
  - **ONNX** — Linux Foundation AI & Data — Apache-2.0 License
  - **PyTorch** — Linux Foundation / Meta — BSD-3-Clause License
  - **OpenCV (`4.5.4`)** — OpenCV Team — Apache-2.0 License
  - **NumPy (`1.26.4`)** — NumPy Developers — BSD-3-Clause License
  - **Pillow** — Alex Clark & Contributors — HPND / MIT-CMU License
