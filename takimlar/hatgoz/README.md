<p align="center">
  <img src="docs/banner.svg" alt="HATGÖZ: sualtı boru hattı bölütleme, T3 Gemstone O1 üzerinde C7x + MMA" width="100%">
</p>

# HATGÖZ

**HATGÖZ, su altı aracının kamerasında boru hattını bulur, yönünü ve görüntü merkezine uzaklığını hesaplar.** Under Pressure olarak hedefimiz, aracın deniz tabanındaki bir hattı yüzeyden komut beklemeden takip edebilmesi. Bunun için görüntüyü doğrudan **T3 Gemstone O1** üzerinde işliyoruz.

[Kurulum ve çalıştırma](#kurulum-ve-çalıştırma) · [Model](#model) · [Sonuçlar](#sonuçlar) · [Demo videosu](#demo-videosu) · [Final etabı](#final-etabı-geliştirme-planı) · [Takım ve lisans](#takım-ve-lisans)

## Problem ve kullanım senaryosu

Bir boru hattını denetlerken araç doğru yönde ilerlese bile akıntı onu yana sürükleyebilir. Kamera kayda devam eder ama boru kadrajdan çıkar. Bunu dalış bittikten sonra fark edersek eksik bölümü görüntülemek için aynı güzergâha geri dönmemiz gerekebilir.

Araç su altındayken hem borunun hangi yöne uzandığını hem de görüntünün merkezine ne kadar yakın olduğunu bilmek istiyoruz. Bu iki ölçümü ayrı ayrı ele alıyoruz.

| Kamerada ne görüyoruz? | HATGÖZ ne ölçüyor? |
|---|---|
| Boru görüntünün ortasından geçiyor ama çapraz uzanıyor. | **Hat açısı** borunun görüntüdeki dikey eksene göre eğimini derece cinsinden verir. |
| Boru dikey uzanıyor ama görüntünün kenarına kaymış. | **Merkeze uzaklık** görüntü merkezinden hat doğrusuna olan en kısa mesafeyi, görüntünün yarı köşegenine oranla yüzde olarak verir. |

Model, her pikseli boru veya arka plan olarak sınıflandırır. [Canlı demo](src/canli_demo.py) boru olarak işaretlenen piksellere bir doğru uydurur. Ekrandaki **mavi alan** modelin bulduğu boruyu, **sarı çizgi** ise tahmin edilen yönü gösterir. Boru maskesi görüntünün %0,5’ini aşmadığında demo açı ve uzaklık göstermez.

**Otonom takibe ne kadar yakınız?** HATGÖZ bu iki ölçümü canlı görüntüden üretiyor. Ancak boru merkezden aynı miktarda sağa veya sola kaydığında ekrandaki uzaklık değeri aynı kalıyor. Sıradaki adımımız, sapmanın yönünü de kontrol yazılımına aktarmak ve aracın hattı kadrajda ne kadar süre tutabildiğini su altında ölçmek. Final etabında bu görsel ölçümleri DVL ve diğer navigasyon sensörleriyle birleştirerek otonom hat takibine geçmeyi hedefliyoruz.

### Görüntüyü neden araçta işliyoruz?

Yüzeyle bağlantı sınırlıyken her kareyi bir bilgisayara gönderip yanıt beklemek hat takibini aksatabilir. HATGÖZ’de görüntü kameradan USB ile karta gelir. Karttaki A53 çekirdekleri görüntüyü hazırlar, C7x ve MMA modelin **128 ONNX düğümünün tamamını** çalıştırır. A53 çekirdekleri de çıkan maskeden hat yönünü hesaplar. Yerel ağ bağlantısını yalnızca denemeyi tarayıcıdan izlemek için kullanıyoruz.

| T3 Gemstone O1 üzerinde ne ölçtük? | Sonuç |
|---|---|
| SubPipeMini’den ayırdığımız 110 karede iki sınıfın ortalama IoU değeri | **<!--O:miou-->0,7868<!--/O--> mIoU** |
| Yalnızca boru sınıfının IoU değeri | **<!--O:boru_iou-->0,6632<!--/O-->** |
| Kare başına model çıkarımı | Ortalama **<!--O:gecikme_ort-->49,12<!--/O--> ms**, p95 **<!--O:gecikme_p95-->49,96<!--/O--> ms** |
| Modelin çıkarım hızı | **<!--O:fps-->20,4<!--/O--> kare/sn** |

Süreyi, hazır görüntüyü modele verdiğimiz andan çıktıyı aldığımız ana kadar ölçtük. Kamera aktarımı, görüntü hazırlama ve çizim bu süreye dahil değil. [Sonuçlar](#sonuçlar) bölümünde aynı modeli yalnızca CPU’da çalıştırdığımızda ne değiştiğini ve farklı bir ortamda yaptığımız denemeyi paylaşıyoruz.

## Donanım düzeneği

| Bileşen | Denemede kullandığımız yapılandırma |
|---|---|
| Kart | T3 Gemstone O1, TI AM67A, 4 × Arm Cortex-A53 (1,4 GHz), 4 GB LPDDR4 |
| Hızlandırıcı | Karttaki iki C7x DSP + MMA biriminden birini kullandık. Modeli TIDL ile INT8 olarak derledik. |
| Kamera | SJCAM SJ4000, USB üzerinden UVC, “PC Camera” modu |
| Görüntü | 1280 × 720 MJPEG, 30 kare/sn. Kartta iki kamera karesi arasında 33,3 ms ölçtük. |
| Bağlantı | Linux `uvcvideo` sürücüsü, denememizde `/dev/video2` |
| İzleme | Kartın hazırladığı MJPEG akışı ve ölçümler aynı ağdaki bilgisayarın tarayıcısında görüntülenir. |

![Eğitim ve derlemeden T3 Gemstone O1 üzerinde kamera görüntüsünün işlenmesine kadar HATGÖZ iş akışı](docs/akis.svg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra iki yol da internet bağlantısı olmadan çalışır.

```bash
# 0. Kart şartnamedeki "Referans Ortam Kurulumu" adımlarıyla hazırlanmış olmalı.
#    Açılışta C7x iletişim kanallarını doğrula. Her "rpmsg host is online" satırı için
#    bir "creating channel rpmsg_chrdev" görmüyorsan kartı yeniden başlat.
dmesg | grep -E "rpmsg host is online|creating channel rpmsg_chrdev"

# 1. Repo
git clone https://github.com/fkuyumcu/challenge-01.git
cd challenge-01

# 2. test-seti/ ile değerlendirme (Jüri Heyeti'nin yolu). requirements.txt'deki
#    pillow==10.4.0 takıma özel sanal ortama kurulur; model ve artifacts repoda.
sudo python3 olcum/calistir.py --takim hatgoz
```

### Canlı demo: SJ4000 → C7x → tarayıcı

```bash
# Kamera, çizim ve yazı tipi paketleri (bir kez, internet açıkken)
sudo apt install -y python3-opencv python3-pil fonts-dejavu-core kernel-module-uvcvideo-6.12.24-ti
sudo modprobe uvcvideo
# SJ4000'in USB kipi "PC Camera" olmalı. Aygıt /dev/video2 (video0 ve video1 VPU kodlayıcısıdır).

cd takimlar/hatgoz
sudo -E python3 src/canli_demo.py
# Aynı ağdaki bilgisayarda:  http://<kart-ip>:8080
```

TIDL `/dev/mem` ve rpmsg aygıtlarını kullandığı için demo root ister; root değilsen hiç başlamaz. Başlamadan önce artifacts klasörünü, TIDL sağlayıcısını ve rpmsg kanallarını denetler, oturum TIDL'e bağlanmazsa sessizce CPU'ya düşmek yerine durur. `import cv2` bir NumPy sürüm hatası verirse: `sudo pip3 install --no-deps opencv-python-headless==4.10.0.84`.

| Seçenek | İşlev |
|---|---|
| `--kaynak` | `/dev/videoN`, bir video dosyası ya da görüntü klasörü (varsayılan `/dev/video2`) |
| `--c7x-yuk [yol]` | `perf_stats` ile C7x yükünü panelde gösterir |
| `--min-bilesen N` | 512×512 ölçeğinde N pikselden küçük kopuk lekeleri atar (varsayılan kapalı) |
| `--renk gruvbox` | Boru etiketini gruvbox mavisiyle boyar (varsayılan doygun mavi) |
| `--kaydet dosya.avi` | İşlenmiş görüntüyü kaydeder |
| `--cpu` | Yalnızca geliştirme: C7x yerine CPU. Ekranda kırmızı "CPU · TEST KİPİ" yazar |

Tarayıcı panelinde açı ve uzaklıkla birlikte kamera hızı, çıkarım süresi, kart içi gecikme, A53 yükü ve yonga sıcaklığını izleyebilirsiniz.

Kameranız yoksa aynı paneli kartta, depodaki [SubPipeMini test görüntüleri](test-seti/README.md) ile deneyebilirsiniz. Aşağıdaki komutu `takimlar/hatgoz` dizininde çalıştırın. Bu seçenek kayıtlı kareleri gösterir.

```bash
sudo -E python3 src/canli_demo.py --kaynak test-seti/goruntuler
```

### Eğitimi ve derlemeyi yeniden üretmek (kart dışında)

```bash
# Mac (Apple M2, MPS) ya da CUDA'lı bir Linux; training/ içinde
V="/veri/SubPipeMini/DATA/Segmentation"  # Kendi veri dizininize göre değiştirin
python3 egit.py --veri "$V" --cikti calismalar/augmentasyonlu
python3 egit.py --veri "$V" --cikti calismalar/augmentasyonsuz --augment-yok    # ablasyon
python3 olcum.py --ckpt calismalar/augmentasyonlu/en_iyi.pt --veri "$V" --bol test
python3 disa_aktar.py --ckpt calismalar/augmentasyonlu/en_iyi.pt              # ONNX, tek dosya, IR 9
python3 test_seti_olustur.py --veri "$V"                                       # test-seti/

# x86 Linux, edgeai-tidl-tools 11_00_06_00 kurulu ve setup.sh source edilmiş (SOC=am67a)
python3 kalibrasyon_sec.py --veri "$V" --kare 20 --cikti kalibrasyon           # yalnız eğitim bölümü
python3 derle.py --onnx model.onnx --kalibrasyon kalibrasyon --kare 20 --dongu 10 --olcek-tipi 4 --cikti artifacts
```

Ayrıntılar: [training/README.md](training/README.md).

## Model

- **Mimari:** DeepLabV3+ hafif sürüm. MobileNetV2 omurga (ImageNet ön eğitimli), çıkış adımı 16; ASPP, genişletme oranları 6, 12 ve 18 olan derinlik ayrışık evrişimlerle kurulu ve küresel havuzlama dalı yok; kod çözücü 4 adımlı düşük seviye özelliklerle birleşir. 3,99 M parametre. Giriş 1×3×512×512, çıkış ham logit 1×2×512×512.
- **Model biçimi:** ONNX (opset 17, IR 9, tek dosya, 15,1 MB) ve TIDL artifacts (INT8, kanal başına asimetrik ölçek, C7x kodu).
- **Model dosyaları:** repo içinde, [`model/`](model/README.md) altında: `model.onnx` ve `artifacts/`.
- **Görev türü:** anlamsal bölütleme, 2 sınıf (`arka_plan`, `boru`).
- **Başarım metriği ve gerekçesi:** test setinde toplu **mIoU**; yanında her zaman boru sınıfının IoU'su ve Dice skoru. Gerekçe aşağıda, [Neden bu metrik](#neden-bu-metrik).
- **Eğitim verisi:** [SubPipe](https://zenodo.org/records/12666132) veri setinin bölütleme alt kümesi SubPipeMini (Oceanscan-MST, CC BY 4.0). Bir LAUV'nin boru hattı muayene görevinde çektiği tek bir dalış: 647 etiketli kare, 2704×1520 RGB, yaklaşık 7,5 dakika, ardışık kareler arası medyan 0,83 sn. Maskeler paletli PNG; pikselin yüzde 15,8'i boru.
- **Test verisi:** [`test-seti/`](test-seti/README.md): dalışın **son** yüzde 20'si, 110 kare, maskeler tek kanallı 8 bit PNG (0 arka plan, 1 boru). Eğitimden zamanla ayrılır ve arada 20 karelik bir tampon hiçbir sette kullanılmaz. Kalibrasyon kareleri de yalnızca eğitim bölümünden seçilir.
- **Eğitim süreci:** PyTorch, Apple M2 (MPS). AdamW (öğrenme hızı 3e-4, ağırlık azaltma 1e-4), kosinüs çizelgesi, batch 8, çapraz entropi + Dice kaybı, fizik tabanlı sualtı augmentasyonu; 40 epoka kadar, doğrulama IoU'suna göre en iyi kontrol noktası saklanır (bizim koşumuzda 19. epok). Betikler [`training/`](training/README.md) altında.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00 ile x86 Linux'ta; ONNX Runtime'ın TIDL derleme sağlayıcısı, INT8, kanal başına asimetrik ölçek (`quantization_scale_type` 4), `accuracy_level` 1, eğitim bölümünden 20 kalibrasyon karesi, 10 bias kalibrasyon döngüsü. Ayrıntı ve TI belgelerinden dayanaklar: [TI belgelerine göre derleme](#ti-belgelerine-göre-derleme).
- **Hızlandırıcıda / CPU'da çalışan kısım:** ağın 128 düğümünün tamamı C7x + MMA'da (tek subgraph); float32 ile INT8 arasındaki giriş ve çıkış dönüşümü de DSP'de. CPU'da (A53) yalnızca görüntü okuma ve çözme, 512×512 küçültme, normalizasyon, argmax ve metrik/çizim kalır. Tablo: [Hızlandırıcıda ve CPU'da çalışan kısım](#hızlandırıcıda-ve-cpuda-çalışan-kısım).
- **Hazır model kullanıldıysa:** yalnızca omurgada torchvision'ın MobileNetV2 ImageNet ağırlıkları başlangıç olarak kullanıldı; ağın tamamı SubPipe üzerinde eğitildi.

### Fizik tabanlı sualtı augmentasyonu

Elimizde tek bir dalış var. Modelin farklı su koşullarına dayanması için eğitim görüntülerine sualtı görüntü oluşumu modelini rastgele parametrelerle uyguluyoruz:

$$I_c = J_c\, e^{-\beta_c d} + B_c \left(1 - e^{-\beta_c d}\right), \qquad c \in \{R, G, B\}$$

Burada $J$ sahnenin kendisi, $\beta_c$ kanal başına zayıflama katsayısı (kırmızı 0,45 ile 1,45, yeşil 0,10 ile 0,50, mavi 0,12 ile 0,65), $B_c$ mavi yeşil saçılma ışığı (parlaklık 0,25 ile 0,80) ve $d$ rastgele bir derinlik eğimidir. Üstüne Gauss bulanıklığı (σ 0,4 ile 1,8), parlaklık, kontrast ve gürültü; görüntü ve maskeye birlikte yatay ve dikey çevirme, 90° döndürme ve rastgele kırpma. Kod: [`training/augment.py`](training/augment.py).

### Neden zamansal bölme

SubPipeMini tek ve kesintisiz bir dalış. Ardışık kareler aynı sahneyi, aynı ışığı, aynı suyu ve aynı deniz tabanını paylaşır. Rastgele bölmede test karelerinin hemen komşuları eğitimde olur ve skor modelin genelleme gücünü değil sahneyi ezberlemesini ölçer. Bu yüzden veriyi zamana göre böldük: ilk yüzde 65 eğitim (420), sonraki yüzde 15 doğrulama (77), son yüzde 20 test (110); iki sınıra 20'şer kare tampon koyduk ve bu 40 kare hiçbir yerde kullanılmadı. Bölme [`training/veri.py`](training/veri.py) içindeki tek bir fonksiyonda ve eğitim, kalibrasyon seçimi, test seti üretimi ile ölçüm hep aynı fonksiyonu çağırıyor.

### Neden bu metrik

Test görüntülerindeki piksellerin yaklaşık %16’sı boruya ait. Her piksele “arka plan” diyen bir model bile yaklaşık %84 piksel doğruluğuna ulaşabilir. Oysa bu durumda araç tek bir karede bile borunun yönünü bulamaz.

**IoU**, tahmin edilen alan ile etiketli alanın kesişimini birleşimine böler. Böylece hem gözden kaçan boru parçaları hem de yanlışlıkla boru sayılan zemin skoru düşürür. İki sınıfın IoU değerlerinin ortalamasını (**mIoU**) yarışma metriği olarak bildiriyoruz. Hattı ne kadar iyi ayırdığımızı görebilmek için **boru IoU** ve **boru Dice** değerlerini ayrıca veriyoruz.

Her sınıf için kesişim ve birleşim alanlarını tüm test karelerinde toplayıp tek bir oran hesaplıyoruz. Böylece borunun hem etikette hem tahminde bulunmadığı bir karede sıfıra bölme sorunu oluşmuyor. Maske değeri 255 olan pikselleri hesaba katmıyoruz. Bu skorlar piksel düzeyindeki örtüşmeyi ölçüyor. Açı hatasını ve aracın izlediği rotayı ayrıca değerlendirmek gerekiyor.

### TI belgelerine göre derleme

Modeli biz eğittik; hızlandırıcıya taşıma adımlarını TI'nin kendi belgelerine göre kurduk. Alıntılar, derlemede kullandığımız [edgeai-tidl-tools 11_00_06_00](https://github.com/TexasInstruments/edgeai-tidl-tools/tree/11_00_06_00) etiketindeki belgelerden ve TI'nin AM67A sayfalarından.

| Konu | TI belgesi | Bizde |
|---|---|---|
| Hızlandırıcı | AM67A: *"Two Deep Learning Accelerators (up to 4 TOPS total)"*, her biri *"Matrix Multiply Accelerator (MMA), up to 2 TOPS (8b)"* içerir ([AM67A](https://www.ti.com/product/AM67A)). *"The C7xMMA is a tightly coupled C7x SIMD DSP and matrix multiplier accelerator (MMA)."* ([SPRADP7A](https://www.ti.com/document-viewer/lit/html/SPRADP7A/GUID-C8AE685B-B4A0-4F7C-A6A1-5C051C53E324)) | MMA sabit noktalı tam sayı aritmetiği yapar (TOPS değeri 8 bit için); float32 model doğrudan koşamaz, bu yüzden INT8'e nicemledik |
| TIDL nedir | TIDL, *"heterogeneous execution of DNNs across cortex-A based MPUs, TI’s latest generation C7x DSP and TI's DNN accelerator (MMA)"* sağlar ([README](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/README.md)) | ONNX Runtime + TIDL sağlayıcısı; ağın tamamı C7x + MMA'da |
| Derleme nerede | Araçlar *"shall be used for model compilation on X86"* ([README](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/README.md)); kullanıcı *"run the model compilation (sub-graph(s) creation and quantization) on PC"* ([osrt_python](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/examples/osrt_python/README.md)) | x86 Linux'ta derledik, artifacts'i karta taşıdık |
| Sürüm | 11_00_06_00 etiketi AM67A (J722S) için *"Processor SDK LINUX 11.00.00.08"* ile eşleşir ([sürüm tablosu](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/docs/version_compatibility_table.md)); `c7x_firmware_version` varsayılanı *"11_00_00_00"* | Kart paketi t3-gem-o1-edgeai 11.0; derleme günlüğünde C7x firmware 11_00_00_00. Daha yeni yama etiketleri kartta firmware güncellemesi istediği için kullanılmadı |
| Desteklenen işlemler | Listede olmayan işlem için *"any unsupported operator will execute on cortex-A Core"* ([desteklenen işlemler](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/docs/supported_ops_rts_versions.md)) | Grafiği yalnızca listedeki işlemlerle ve kısıtlarına uyarak kurduk; CPU'ya düşen düğüm sıfır (aşağıdaki tablo) |
| Nicemleme | Eğitim sonrası nicemleme *"requires representative calibration data to determine scales & zero points"* ([nicemleme](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/docs/tidl_fsg_quantization.md)) | Kalibrasyon kareleri eğitim bölümüne eşit aralıkla yayıldı; ilk denememizde 20 kare dalışın ilk 16 saniyesinden geliyordu, bu yüzden düzelttik |
| Doğruluk düzeyi | `accuracy_level` 1: *"higher accuracy (advanced bias calibration)"*; `calibration_frames`: *"min 10 frames recommended"*; `calibration_iterations`: *"Any - min 10 recommended"* ([osrt_python](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/examples/osrt_python/README.md)) | `accuracy_level` 1, `tensor_bits` 8, 20 kalibrasyon karesi, 10 döngü |
| Ölçek tipi | *"It is recommended to set "advanced_options:quantization_scale_type" to 4 (Asymmetric quantization) for devices which can support it"* ([nicemleme](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/docs/tidl_fsg_quantization.md)); 4: *"Asymmetric, Per-channel Quantization"* ([osrt_python](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/examples/osrt_python/README.md)) | 4. İlk derlememizde varsayılan 0'dı ve boru IoU'su float32'ye göre 0,239 düşüyordu; 4 ile fark 0,001 ([Nicemleme](#nicemleme-tinin-önerdiği-ayarların-etkisi)) |
| Veri dönüşümü | `add_data_convert_ops`: giriş ve çıkış dönüşümünü modele gömer ve *"performs the same in DSP instead of ARM"* ([osrt_python](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/examples/osrt_python/README.md)) | 3: float32 ↔ INT8 dönüşümü de C7x'te |

### Hızlandırıcıda ve CPU'da çalışan kısım

| Aşama | Nerede |
|---|---|
| JPEG / MJPEG çözme, 512×512 küçültme, normalizasyon | A53 (CPU) |
| Girişin float32 → INT8 dönüşümü | C7x (`add_data_convert_ops` 3) |
| **Ağın 128 ONNX düğümü, tek subgraph** | **C7x + MMA** |
| Çıkışın INT8 → float32 dönüşümü | C7x |
| argmax, metrikler, canlı demoda maske çizimi ve hat yönü | A53 (CPU) |

İşlem bazında, TI'nin desteklenen işlemler tablosundaki karşılıkları ve uyduğumuz kısıtlar:

| ONNX işlemi | Adet | TIDL katmanı | TI kısıtı | Grafiğimizde |
|---|---:|---|---|---|
| Conv | 66 | `TIDL_ConvolutionLayer` | Derinlik evrişimi yalnızca 3x3s1, 3x3s2, 5x5 ve 7x7 belirli adımlarla | Derinlik evrişimleri hep 3×3, adım 1 ya da 2 |
| Clip | 35 | `TIDL_ClipLayer` | *"Only min <= 0 and max > 0 is supported"* | ReLU6: 0 ve 6 |
| Relu | 13 | `TIDL_ReLULayer` | | |
| Add | 10 | `TIDL_EltWiseLayer` | Yalnızca 2 giriş | Artık bağlantılar, 2 giriş |
| Concat | 2 | `TIDL_ConcatLayer` | Eksen yalnızca -3, -2, -1 | Kanal ekseni (NCHW'de -3) |
| Resize | 2 | `TIDL_ResizeLayer` | Yalnızca `nearest` ve `linear`; ölçek 2'nin kuvveti | `linear`, `half_pixel`, ×4 ve ×4 |

TIDL derlemesi sırasında Clip ve Relu aktivasyonlarını evrişimlerin içine kaynaştırdı ve ağ C7x'te 84 katman olarak koşuyor.

Kartta ilk doğrulama koşusunun günlüğü (ilk derleme, test setinin ilk 10 karesi; tek subgraph ve 128 / 128 düğüm son derlemede de aynı):

```
$ sudo -E python3 kartta.py --onnx model.onnx --artifacts artifacts --kare 10 ...
saglayicilar: ['TIDLExecutionProvider', 'TIDLCompilationProvider', 'CPUExecutionProvider']
libtidl_onnxrt_EP loaded
Final number of subgraphs created are : 1, - Offloaded Nodes - 128, Total Nodes - 128
oturum acildi. bagli saglayicilar: ['TIDLExecutionProvider', 'CPUExecutionProvider']

[C7x + MMA (TIDL)]  10 kare
  gecikme ort    48.56 ms   p50    48.40   p95    49.39   min    48.32
  saf cikarim fps           20.59
```

`src/degerlendir.py` ve `src/canli_demo.py`, TIDL sağlayıcısı yoksa ya da oturum ona bağlanmazsa durur. Hızlandırıcı olmadan ölçüm yapılmaz, yani bu repodaki hiçbir sayı sessizce CPU'da üretilmiş olamaz.

## Sonuçlar

### T3 Gemstone O1 üzerinde 110 karelik test

`sudo python3 olcum/calistir.py --takim hatgoz` çıktısı (`sonuc.json`); T3 Gemstone O1, INT8, C7x + MMA, 110 kare.

| Metrik | Değer |
|---|---|
| **mIoU** (bildirilen) | **<!--O:miou-->0,7868<!--/O-->** |
| Boru IoU | <!--O:boru_iou-->0,6632<!--/O--> |
| Arka plan IoU | <!--O:arka_iou-->0,9105<!--/O--> |
| Boru Dice | <!--O:dice-->0,7975<!--/O--> |
| Piksel doğruluğu | <!--O:piksel-->0,9239<!--/O--> |
| FPS (çıkarım) | <!--O:fps-->20,4<!--/O--> |
| Gecikme ortalama / p95 (ms) | <!--O:gecikme_ort-->49,12<!--/O--> / <!--O:gecikme_p95-->49,96<!--/O--> |

Gecikme ve FPS, hazır girdi tensöründen çıktıya kadar geçen model çıkarımıdır. 4 megapiksellik JPEG'in diskten okunup çözülmesini de içeren uçtan uca süre `sonuc.json` içinde ek metrik olarak yazılır; canlı kamerada bu adım 1280×720 MJPEG için çok daha kısadır.

### Aynı model CPU’da ne kadar sürüyor?

| | C7x + MMA (TIDL, INT8) | 4× Cortex-A53 (ONNX Runtime, float32) |
|---|---|---|
| Çıkarım (ms) | <!--O:gecikme_ort-->49,12<!--/O--> | <!--O:cpu_ms-->2006<!--/O--> |
| Hızlanma | <!--O:hizlanma-->40,8<!--/O--> kat | 1 kat |
| Maske uyumu (C7x INT8 ile CPU float32) | <!--O:uyum-->%99,5<!--/O--> | referans |

İki taraf aynı ONNX modelini aynı girdi tensörleriyle çalıştırır. `degerlendir.py` bu karşılaştırmayı Jüri Heyeti'nin kartında da yeniden yapar (`HATGOZ_CPU_KARE`, varsayılan 5 kare). Maske uyumu, INT8 nicemlemenin float32'nin piksel kararlarını ne kadar koruduğunu gösterir.

### Nicemleme: TI'nin önerdiği ayarların etkisi

Aynı model, aynı 20 kalibrasyon karesi, aynı test seti; kartta `olcum/calistir.py` ile ölçüldü. Tek fark derleme ayarları.

| | İlk derleme | TI önerisi | Float32 (PyTorch, Mac) |
|---|---|---|---|
| `quantization_scale_type` | 0, simetrik | 4, kanal başına asimetrik | |
| `calibration_iterations` | 5 | 10 | |
| mIoU | 0,6544 | **0,7868** | 0,7876 |
| Boru IoU | 0,4254 | **0,6632** | 0,6643 |
| Arka plan IoU | 0,8833 | **0,9105** | 0,9108 |
| Boru Dice | 0,5969 | **0,7975** | 0,7983 |
| Piksel doğruluğu | 0,8926 | **0,9239** | 0,9242 |
| C7x çıkarım (ms) | 48,58 | 49,12 | |
| CPU float32 ile maske uyumu | %92,9 | **%99,5** | |

İlk derlemede her katman tek bir ölçekle 8 bite sıkıştırılıyordu. MobileNetV2'nin derinlik evrişimlerinde kanalların değer aralıkları birbirinden çok farklı; tek ölçek dar aralıklı kanalları eziyor ve boru IoU'su 0,239 düşüyordu. TI'nin önerdiği kanal başına asimetrik ölçek ve önerilen en az 10 bias kalibrasyon döngüsüyle kayıp 0,001'e indi. Bedeli çıkarımda 0,5 ms (yüzde 1).

### Float32 referansı (aynı 110 kare, PyTorch)

| Metrik | Değer |
|---|---|
| mIoU | 0,7876 |
| Boru IoU | 0,6643 |
| Arka plan IoU | 0,9108 |
| Boru Dice | 0,7983 |
| Piksel doğruluğu | 0,9242 |

### Veri artırmanın doğrulama skoruna etkisi

Aynı tohum, aynı bölme, aynı mimari; tek fark augmentasyon.

| | Augmentasyonlu | Augmentasyonsuz |
|---|---|---|
| En iyi doğrulama boru IoU | **0,8461** (19. epok) | 0,8255 (11. epok) |
| Son eğitim kaybı | yaklaşık 0,30 | 0,045 |

Veri artırma kullandığımızda en iyi doğrulama boru IoU değeri 0,0206 arttı. Bu farkı aynı dalışın doğrulama bölümünde ölçtük. Farklı bir deniz sahasında ne kadar kazanç sağlayacağını henüz bilmiyoruz.

### Alan dışı test (SJ4000, 20 kare)

Resmi test seti SubPipe'tan geliyor ve eğitimle aynı dalıştan. Farklı bir ortamı denemek için SJ4000 ile su dolu küvetteki metal duş hortumunun 26 fotoğrafını çektik. Etiketlerini kontrol ettikten sonra 20 kareyi değerlendirdik. Bu görüntüleri eğitim, eşik seçimi veya model seçimi için kullanmadık.

| | Küvet seti, kartta (INT8) |
|---|---|
| mIoU | <!--O:kuvet_miou-->0,8340<!--/O--> |
| Boru IoU | <!--O:kuvet_boru_iou-->0,7323<!--/O--> |
| Arka plan IoU | <!--O:kuvet_arka_iou-->0,9357<!--/O--> |
| Boru Dice | <!--O:kuvet_dice-->0,8455<!--/O--> |
| Piksel doğruluğu | <!--O:kuvet_piksel-->0,9453<!--/O--> |

- **Etiketler modelden bağımsız.** Maskeler klasik görüntü işlemeyle yarı otomatik üretildi ([`training/kuvet_etiketle.py`](training/kuvet_etiketle.py): halka dokusu ve koyuluk, GrabCut, kenarlara sağlam polinom) ve takım tarafından tek tek gözden geçirildi. Model etiket üretiminde hiç çalıştırılmadı; aksi halde model kendini ölçmüş olurdu.
- **Dışarıda kalan 6 kare, model çalıştırılmadan önce belirlendi.** Seçim yalnız etiket kalitesine bakılarak yapıldı: 5 karede gider tıpası klasik yöntemin maskesine karıştı ya da maske hiç çıkmadı, 1 kare ise geniş açılı bir küvet görüntüsü. Bu yüzden sette metal tıpanın kadrajda olduğu kareler yok.
- **Hataların dağılımı.** Model piksellerin %18,2’sini, etiketler ise %17,1’ini boru olarak gösteriyor. Tüm piksellerin %3,3’ü yanlış pozitif, %2,2’si yanlış negatif.
- **Ölçüm resmi değerlendiriciyle aynı.** Aynı `src/degerlendir.py`, aynı 512×512 çözünürlük ve aynı toplu IoU; tek fark `TEST_SETI` ortam değişkeni. Kaynak dosya eşlemesi [`kuvet-seti/kaynak_eslesme.csv`](kuvet-seti/kaynak_eslesme.csv) içinde.

### Doğrulama ile test arasındaki fark ve sınırlar

- **Dalışın sonunda boru kadrajda daha az yer kaplıyor.** Float32 modelin boru IoU değeri doğrulamada 0,8461, testte 0,6643. Doğrulamada boru piksellerinin gerçek oranı %22,1 ve modelin tahmini %22,7. Testte gerçek oran %16,4’e düşerken model hâlâ %21,2 tahmin ediyor. Doğrulama kümesinde 0,30 ile 0,90 arasında denediğimiz eşiklerden en iyi sonucu 0,50 verdi. Test için bu eşiği değiştirmedik.
- **Tek dalış, tek alan dışı sahne.** Eğitim verisinin tamamı tek bir dalıştan. Başka bir sahadaki genellemeyi yalnız 20 karelik küvet setinde ölçtük; bu set küçük, gerçek deniz koşullarının yerini tutmuyor.
- **İki hızlandırıcıdan biri kullanılıyor.** AM67A'da iki C7x + MMA var; model `num_cores` 1 ile derlendi. TI'nin çok çekirdekli düşük gecikme kipi (`inference_mode` 2, [çok çekirdekli çıkarım](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/docs/tidl_fsg_multi_c7x.md)) ikincisini de kullanabilir; `training/derle.py --cekirdek 2 --gecikme-modu` bunu destekliyor, ölçülmedi.
- **Kalibrasyon karesi sayısı.** TI, `accuracy_level` 1'de *"using 50 or more number of images gives considerable accuracy boost"* diyor ([nicemleme](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/docs/tidl_fsg_quantization.md)). 20 kareyle float32'nin 0,001 yakınına geldiğimiz için buradan beklenen kazanç sınırlı. `training/kalibrasyon_sec.py --kare 50` ve `training/derle.py --kare 50` bunu destekliyor.

## Demo videosu

**YouTube** · <!--O:video-->⏳ Demo bağlantısı eklenecek.<!--/O-->

| Deniz tabanındaki boru | Canlı denemede kullandığımız metal hortum |
|---|---|
| ![SubPipeMini test kümesinde deniz tabanındaki boru](test-seti/goruntuler/ornek_101.jpg) | ![SJ4000 ile küvette çektiğimiz metal hortum](kuvet-seti/goruntuler/ornek_008.jpg) |
| [SubPipeMini](https://zenodo.org/records/12666132) · Oceanscan-MST · CC BY 4.0 | [Under Pressure küvet deneyi](kuvet-seti/README.md) |

Yukarıdaki iki kare kameradan gelen işlenmemiş görüntülerdir. Soldaki kare, modelin eğitiminde kullandığımız dalışın test için ayırdığımız bölümünden. Sağdaki kareyi ise kendi kameramızla çektik. Küvet görüntülerini eğitime, kalibrasyona veya model seçimine katmadık.

Canlı denemede SJ4000’i sabit tutup suyun içindeki hortumun yerini ve açısını değiştirdik. Tarayıcıda mavi maskenin hortumu ne kadar kapladığını ve sarı çizginin hortumla birlikte nasıl döndüğünü izledik. Hortumun görüntü merkezinden uzaklaşmasıyla paneldeki uzaklık değeri değişiyor. Bu deneme, farklı bir kamera ve ortamda görüntü işleme akışını sınamamızı sağladı. Deniz akıntısında araç kontrolünü sınamak için ayrıca saha testi gerekiyor.

## Bu yarışmadaki katkı

Under Pressure olarak daha önce otonom su altı aracımızın kontrol sistemi üzerinde çalıştık ve T3 Gemstone O1 üzerinde PX4’ü çalıştırdık. **HATGÖZ’ü bu yarışma için geliştirdik.** Önceki araç deneyimimizden yola çıkarak boruyu kadrajda tutmak için gereken görsel ölçümlere odaklandık.

1. SubPipeMini görüntülerini çekim sırasına göre ayırdık. Su altında ışığın ve görüş mesafesinin değişimini taklit eden veri artırma yöntemlerini karşılaştırdık.
2. MobileNetV2 tabanlı hafif bir DeepLabV3+ modeli eğittik. Modeli ONNX biçiminde dışa aktardık ve TIDL ile derledik. İlk INT8 derlemesinde düşen boru IoU değerini, kanal başına ölçekleme ve kalibrasyon ayarlarını değiştirerek 0,4254’ten <!--O:boru_iou-->0,6632<!--/O-->’ye çıkardık.
3. Kartta değerlendirme betiğini, USB kameradan gelen görüntüde hat açısını ve uzaklığını hesaplayan uygulamayı ve sonuçları gösteren tarayıcı panelini geliştirdik.

## Final etabı geliştirme planı

İlk etapta HATGÖZ'ün görsel algılama katmanına odaklandık: boru hattını T3 Gemstone O1 üzerinde gerçek zamanlı olarak bölütlüyor, yönünü ve görüntü merkezine uzaklığını hesaplıyoruz. Final etabında hedefimiz bu algılama katmanını, aracın konum ve hareket bilgisini de kullanabilen otonom bir hat takip sistemine dönüştürmek.

Bunun için [SubPipeMini](https://zenodo.org/records/12666132) bölütleme görüntülerinin ötesine geçerek [SubPipe'ın tam veri setindeki](https://github.com/remaro-network/SubPipe-dataset) zaman damgalı kamera ve navigasyon kayıtlarını kullanacağız.

| Veri | Final etabında kullanım amacı |
|---|---|
| DVL (Doppler Velocity Log) | Aracın deniz tabanına göre hızını uygun ölçüm koşullarında kestirmek, yanal sürüklenmeyi izlemek ve hareket kestirimini desteklemek. |
| Ataletsel navigasyon (INS; ivme, açısal hız ve yönelim) | Aracın hareketini ve yönünü takip etmek, DVL ile görsel ölçümleri ortak bir koordinat sisteminde birleştirmek. |
| Derinlik ve tabandan yükseklik | Aracın boruyu görüntüleyebileceği çalışma mesafesini korumaya yönelik kontrolü desteklemek. |
| Diğer kamera dizileri ve yan taramalı sonar (SSS) | Görüntü tabanlı takibi farklı koşullarda değerlendirmek ve borunun kamera görüntüsünde seçilemediği durumlarda akustik algılama olanağını araştırmak. |

Zaman eşleştirmesi yapılmış verilerle sensör füzyonunu önce kayıtlar üzerinde geliştireceğiz. Kameradan elde edilen hat açısını ve işaretli yanal sapmayı hareket kestirimiyle birleştirip PX4 tabanlı araç kontrol sistemine aktaracağız. Özellikle akıntının aracı hattan uzaklaştırdığı veya borunun kısa süreliğine görüş alanından çıktığı senaryolarda takibin sürekliliğini ölçmek istiyoruz. Görüntü çıkarımını Gemstone'un C7x + MMA hızlandırıcısında, navigasyon ve takip hesaplarını kart üzerinde yürüterek yüzey bağlantısına ihtiyaç duymayan bir sistem hedefliyoruz.

**Bu çalışmalar final etabı hedeflerimizdir; mevcut teslimdeki model, TIDL derlemesi ve bildirilen ölçümler yalnızca kamera tabanlı bölütleme görevine aittir.** DVL ve diğer sensör verilerinin entegrasyonu henüz gerçekleştirilmemiştir. Yeni çalışmaların eğitim, doğrulama ve test bölümlerini birbirinden ayırarak değerlendirme verilerinin eğitim veya kalibrasyona sızmasını önleyeceğiz.

## Kullanılan yapay zekâ araçları

Betiklerin yazımı ve hata ayıklama, TI belgelerinin ve yarışma şartnamesinin incelenmesi ve README’nin ilk taslağı için Claude’dan (Anthropic) yararlandık. README’yi düzenlerken ChatGPT’den (OpenAI) destek aldık. Modeli ekip olarak eğitip derledik ve karttaki ölçümleri kendimiz yaptık.

## Takım ve lisans

- **Takım:** Under Pressure
- **Proje:** HATGÖZ
- **Takım Kaptanı:** fkuyumcu
- **Üyeler:** fkuyumcu, plnalaca, eceakdeemir, tuncayarda, Clas0512
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

| Bileşen | Kaynak | Lisans |
|---|---|---|
| SubPipe / SubPipeMini veri seti | [Zenodo 12666132](https://zenodo.org/records/12666132), Oceanscan-MST | CC BY 4.0 |
| MobileNetV2 ImageNet ağırlıkları (yalnızca başlangıç) | torchvision `MobileNet_V2_Weights.IMAGENET1K_V1` | BSD-3-Clause (torchvision); ağırlıklar ImageNet'in kullanım koşullarına da tabi olabilir |
| PyTorch, torchvision | pytorch.org | BSD-3-Clause |
| ONNX | onnx.ai | Apache-2.0 |
| ONNX Runtime (kartta TI'nin TIDL'li sürümü) | onnxruntime.ai, t3-onnxruntime | MIT |
| TI edgeai-tidl-tools 11_00_06_00 | [GitHub](https://github.com/TexasInstruments/edgeai-tidl-tools/tree/11_00_06_00) | Texas Instruments Text File License |
| NumPy, SciPy | numpy.org, scipy.org | BSD-3-Clause |
| Pillow | python-pillow.org | MIT-CMU (HPND) |
| OpenCV | opencv.org | Apache-2.0 |

SubPipe için istenen atıf metni:

> SubPipe is a public dataset of a submarine outfall pipeline, property of Oceanscan-MST. This dataset was acquired with a Light Autonomous Underwater Vehicle by Oceanscan-MST, within the scope of Challenge Camp 1 of the H2020 REMARO project.

## Kaynaklar

- O. Álvarez-Tuñón, L. Ribeiro Marnet, L. Antal, M. Aubard, M. Costa, Y. Brodskiy, *SubPipe: A Submarine Pipeline Inspection Dataset for Segmentation and Visual-inertial Localization*, 2024. [arXiv:2401.17907](https://arxiv.org/abs/2401.17907)
- SubPipe veri seti, sürüm 3.0.1: [zenodo.org/records/12666132](https://zenodo.org/records/12666132)
- TI edgeai-tidl-tools 11_00_06_00: [README](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/README.md), [Python API ve derleme seçenekleri](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/examples/osrt_python/README.md), [desteklenen işlemler](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/docs/supported_ops_rts_versions.md), [nicemleme](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/docs/tidl_fsg_quantization.md), [sürüm uyumluluğu](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/docs/version_compatibility_table.md)
- TI AM67A ürün sayfası: [ti.com/product/AM67A](https://www.ti.com/product/AM67A)
- TI SPRADP7A, *TI Deep Learning Acceleration*: [ti.com](https://www.ti.com/document-viewer/lit/html/SPRADP7A/GUID-C8AE685B-B4A0-4F7C-A6A1-5C051C53E324)
- Yarışma referans reposu ve değerlendirme betiği: [t3gemstone/challenge-01](https://github.com/t3gemstone/challenge-01), [olcum/README.md](../../olcum/README.md)
