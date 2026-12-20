# Çelebi_AI · İHA Görüntüsünde QR Kod Tespiti ve Okuma

T3 Gemstone O1'e bağlı IMX477 kameranın görüntüsünde QR kodları C7x/MMA hızlandırıcısında çalışan YOLOX-tiny-lite
modeliyle bulan, içeriğini zbar ile okuyan ve hedef vuruş alanıyla birlikte ekrana çizen gerçek zamanlı uygulama.

## Problem ve kullanım senaryosu

TEKNOFEST Savaşan İHA yarışmasının görevlerinden biri, İHA'nın kamerasıyla yerdeki bir QR kodu bulup
içeriğini okumasıdır. QR kod kamera görüntüsünde küçük, bulanık, eğik ya da kısmen görünür olabilir; İHA hareket
halindeyken kodun hızla bulunması ve kilitlenme dörtgeninin hedef vuruş alanı içinde tutulması gerekir.

Tüm görüntüyü klasik bir QR okuyucuya vermek hem yavaştır hem de küçük kodlarda başarısız olur. Bu yüzden iş iki
aşamaya bölünmüştür: derin öğrenme modeli QR'ın yerini bulur, okuyucu yalnızca bulunan bölgeyi çözer.

İşlemin İHA'nın üzerindeki kartta (uçta) yapılmasının gerekçeleri:

- **Gecikme:** Görüntüyü yere ya da buluta gönderip sonucu beklemek, hareket halindeki bir İHA'da kilitlenmeyi kaçırmaya yol açar.
- **Bağlantı:** Uçuş sırasında yüksek bant genişlikli ve kesintisiz bir veri bağlantısı garanti değildir; kart internet olmadan çalışır.
- **Güç ve ağırlık:** O1'in hızlandırıcısı, ek bir GPU kartı taşımadan modeli gerçek zamanlı çalıştırır.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S), T3 Gemstone OS Minimal v2026.1 + t3-gem-o1-edgeai 11.0
- **Kamera:** Raspberry Pi HQ Camera (Sony IMX477), MIPI CSI-2, kartın **CSI0** konnektörüne bağlı
  (`k3-am67a-t3-gem-o1-csi0-imx477.dtbo` overlay'i)
- **Görüntü işleme hattı:** Sensörün 1920×1080 RAW12 görüntüsü kartın VPAC donanımında ISP'den (tiovxisp) geçer ve
  1280×720'ye ölçeklenir.
- **Kameranın tanıtılması:** Referans imajda IMX477 sürücüsü ve ISP ayarları yoktur; kart bu kamerayı kutudan çıktığı
  haliyle tanımaz. Sürücüyü kartın çekirdeğine göre derledik, ISP ayarlarını hazırladık ve
  [camera-isp-sdk](https://github.com/t3gemstone/camera-isp-sdk) ile kurduk (ayrıntı: "Bu yarışmadaki katkı").
  Kartımızda çalışan dosyaların aynısı [`src/kamera/`](src/kamera/) altındadır; [`kurulum.sh`](kurulum.sh) kurar.
- **Çıktı:** Okunan QR içerikleri terminale yazılır; işlenmiş görüntü ağ üzerinden tarayıcıda izlenir (MJPEG, port 8080).

![Düzenek: IMX477 kamera, şerit kabloyla kartın CSI0 konnektörüne bağlı](docs/duzenek.png)

![Düzenek şeması: kameradan kartın içindeki işlem hattına ve dizüstü bilgisayara](docs/duzenek_sema.png)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (requirements.txt, apt.txt, varsa model dosyalarının indirilmesi ve kurulum.sh)
# Ön koşul: referans ortam (Başlangıç Rehberi) ve /boot/uEnv.txt'te k3-am67a-t3-gem-o1-edgeai-apps.dtbo overlay'i.
# requirements.txt ve apt.txt boştur; model dosyaları repodadır (model/indir.txt yok).
sudo bash takimlar/celebi-ai/kurulum.sh
#   A) model denetimi: dosyaların SHA256'sı, referans ortam (AM67A + t3-gem-o1-edgeai 11.0), C7x'te deneme çıkarımı
#   B) kamera: IMX477 sürücüsü, camera-isp-sdk paketi, tiovxisp eklentisi, /boot/uEnv.txt'e csi0-imx477 overlay'i
#      (src/kamera/ altındaki dosyalardan; yapılmış adımı atlar, değiştirdiği dosyanın yedeğini alır)
#      ve canlı uygulamanın QR okuyucusu zbar (apt-get, sabit sürüm; internet gerekir)
# "canlı kamera uygulaması için kartı bir kez yeniden başlatın" yazarsa (yalnızca ilk kurulumda):
sudo reboot

# Uygulamayı çalıştırma (kamera CSI0'a takılı; repo kök dizininden). Her açılışta kamerayı hazırlar
# (camera-isp-sdk setup), /opt/t3-edgeai-env'i yükler, uygulamayı root olarak başlatır; Ctrl+C durdurur.
sudo bash takimlar/celebi-ai/src/baslat.sh
# Görüntü: tarayıcıda http://<kart-ip>:8080/ (USB ağıyla http://192.168.7.2:8080/); okunan QR'lar terminalde.

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim celebi-ai
```

`olcum/calistir.py` kurulum adımında `kurulum.sh`'ı kendisi, internet açıkken çalıştırır; değerlendirme
(`degerlendir.sh`) kamera kullanmaz, kartın yeniden başlatılmasını gerektirmez. `kurulum.sh`'ın kamera bölümündeki bir
sorun yalnızca uyarı verir, değerlendirmeyi durdurmaz.

Değerlendirmeden önce canlı kamera uygulamasını (`src/baslat.sh`) kapatın: ikisi aynı C7x'i kullanır ve ölçülen
süreler karışır. `kurulum.sh` ve `degerlendir.sh` modeli önce tek görüntüyle dener ([`src/tidl_deneme.py`](src/tidl_deneme.py)),
en çok 120 sn bekler. C7x'lerden birinin yazılımı açılışta hazır olmazsa (çıktıda
`IPC: ERROR: Unable to create TX channels for CPU [c7x_2]`) TIDL sonsuza kadar bekleyebilir; bu durumda betik
asılı kalmaz, açık bir hatayla biter. Çözümü kartı yeniden başlatıp 2 dk beklemektir.

Model kartta derlenmez: TI edgeai-tidl-tools 11_00_06_00'da TIDL derlemesi yalnızca x86 bilgisayarda yapılabilir
(destek tablosunda "Model Compilation: TI SOC ✘"). Derlenmiş INT8 dosyaları AM67A ve SDK 11.0'a özeldir ve referans
ortamda olduğu gibi çalışır; başka bir SDK sürümü için PC'de [`training/tidl_derle.py`](training/tidl_derle.py) ile
yeniden derlenir ([`training/README.md`](training/README.md)).

Referans ortamda Edge AI paketi olarak yalnızca `t3-gem-o1-edgeai` 11.0 kuruludur; `t3-edgeai-dev` kurulu değildir
ve kurulmamalıdır: `t3-gem-o1-edgeai` 11.0-3 bu paketin yerini alır (paket bilgisinde
`Conflicts/Replaces: t3-edgeai-dev (<= 11.0-1)`), `apt install t3-edgeai-dev` denenirse apt `t3-gem-o1-edgeai`'yi
kaldırmayı önerir. camera-isp-sdk belgesi tiovxisp eklentisini kartta yeniden derlemek için `t3-edgeai-dev` ister;
bu yüzden eklenti kartta derlenmez, kartımızda derlenmiş hali `src/kamera/`'dan kurulur. Eklentinin bağlandığı
kütüphanelerin hepsi `t3-gem-o1-edgeai`'nin bağımlılıklarından gelir (`t3-gstreamer`, `edgeai-gst-plugins`,
`edgeai-apps-utils`, `edgeai-tiovx-modules`, `edgeai-tiovx-kernels`, `libti-vision-apps-j722s`). Kartımızda
`t3-edgeai-dev` kurulu değildir ve kamera bu durumda çalışmaktadır.

## Model

- **Mimari:** YOLOX-tiny-lite (TI edgeai-mmdetection; SiLU yerine ReLU), giriş boyutu 416×416, tek sınıf (QR)
- **Model biçimi:** ONNX (opset 11), TIDL ile INT8 derlenmiş; çalıştırma onnxruntime + TIDLExecutionProvider
- **Model dosyaları:** [`model/`](model/) altında (`model.onnx`, `model.prototxt`, `artifacts/`)
- **Görev türü:** Nesne tespiti (QR kodun yeri) + tespit edilen bölgede QR çözme (zbar)
- **Başarım metriği ve gerekçesi:** **mAP@0.5.** Görevde önce QR'ın bulunması gerekir; QR bir kez bulunduğunda
  okuyucu kutuyu %15 genişleterek kırptığı için kutunun piksel düzeyinde tam oturması değil, QR'ın kaçırılmaması ve
  yanlış alarm verilmemesi önemlidir. IoU 0,5 eşiği bunu ölçer. Ek olarak mAP@0.5:0.95 (kutu hassasiyeti),
  0,5 güven eşiğinde precision/recall ve İHA'da gerçek zamanlılık için FPS ve gecikme raporlanır.
- **Eğitim verisi:** Roboflow projesi [`bs-workspace-6msz0/qr-srhem-vb9hp`](https://universe.roboflow.com/bs-workspace-6msz0/qr-srhem-vb9hp),
  sürüm 2 (14 Aralık 2026 dışa aktarımı), lisansı CC BY 4.0. 502 görüntü: eğitim 402, doğrulama 100; tek sınıf (QR),
  sınırlayıcı kutu etiketleri, COCO JSON biçiminde; ön işleme ve artırma uygulanmadan dışa aktarıldı.
- **Test verisi:** [`test-seti/`](test-seti/) altında 174 görüntü, 250 QR; Roboflow'daki genel bir QR veri setinden
  (afiş, tabela, ambalaj, ekran, sanatsal QR'lar), [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)'ndeki
  nesne tespiti biçiminde (YOLO etiketleri, `siniflar.txt`). Eğitim ve doğrulama setlerinde bulunmayan görüntülerdir
  (dosya özetleri ve kaynak adlarıyla karşılaştırıldı). İnsan görünen 26 görüntü çıkarıldı, yönü yanlış kalmış
  9 görüntünün etiketi düzeltildi; ayrıntı `test-seti/README.md`'de. Kaynak: Roboflow projesi
  [`bs-workspace-6msz0/qr-code-ee1km-74faj`](https://universe.roboflow.com/bs-workspace-6msz0/qr-code-ee1km-74faj),
  sürüm 2'nin (herkese açık; toplam 1547 görüntü, YOLOv8 biçimi) doğrulama (valid) bölmesi, lisansı CC BY 4.0.
- **Eğitim süreci:** TI'ın COCO ile eğitilmiş `yolox_tiny_lite_416x416_20220217` ağırlıklarından ince ayar; Google
  Colab (GPU), 80 epoch, batch 16, lr 0,002. Defter ve config [`training/`](training/) altında.

  ![Eğitim kaybı ve doğrulama mAP'si](docs/egitim_grafikleri.png)

  Son epoch'ta doğrulama setinde mAP@0.5 ≈ 1,0, mAP@0.5:0.95 ≈ 0,73 (Colab'daki mmdetection değerlendirmesi).

- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00 ile INT8; eğitim setinden 50 görüntü × 2 tur kalibrasyon,
  YOLOX başı TIDL meta mimarisiyle (`meta_arch_type 6`); ilk katman ve baş çıkışları 16 bit ([`training/tidl_derle.py`](training/tidl_derle.py)).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Modelin 269 düğümünün tamamı (omurga, boyun, baş, kutu çözümü ve NMS)
  tek alt grafik olarak **C7x/MMA**'da çalışır; CPU'da kalan katman yoktur. Kamera görüntüsünün ISP işlemesi ve
  ölçeklenmesi **VPAC** donanımında yapılır. **A53 CPU'da** yalnızca renk dönüşümü (NV12→BGR), 416×416 ön işleme,
  kareler arası kutu eşleme, QR çözme (zbar), çizim ve JPEG kodlama çalışır.
- **Hazır model kullanıldıysa:** Hazır bir QR modeli kullanılmadı. Eğitim, TI model zoo'daki COCO ile eğitilmiş
  `yolox_tiny_lite_416x416_20220217` ağırlıklarından ince ayarla başladı (TI edgeai-tensorlab, lisansı aşağıda).

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde (174 görüntü, 250 QR) kartta elde edilen sonuçlar (`sonuc.json`;
T3 Gemstone O1, Ubuntu 22.04.5, t3-gem-o1-edgeai 11.0-3, root, internetsiz; 2026-12-19, durum `basarili`):

| | Değer |
|---|---|
| mAP@0.5 | **0,7086** |
| mAP@0.5:0.95 | 0,3388 |
| precision / recall (güven ≥ 0,5) | 0,842 / 0,744 |
| FPS, yalnız model (C7x/MMA) | **70,9** |
| FPS, uçtan uca (A53'te ön işleme + model + kutu çözümü; `sonuc.json`'daki `fps`) | 45,3 |
| Gecikme ortalama / p95 (ms) | 22,07 / 23,80 |
| Yalnız model (C7x/MMA) ortalama gecikme (ms) | 14,11 |

`sonuc.json`'daki `fps` ve gecikme uçtan uca ölçülür: görüntü başına A53'te yaklaşık 7 ms süren ön işleme
(416×416'ya ölçekleme, dolgu, kayan noktaya ve NCHW düzenine çevirme) de dahildir. Modelin kendisi C7x/MMA'da
14,11 ms'de (70,9 FPS) çalışır.

Aynı INT8 model PC'deki TIDL benzetiminde de 0,7086 mAP@0.5 verdi; kart sonucu benzetimle aynıdır. Test seti eğitim
verisinden farklı ve daha zor bir dağılımdır (küçük, sanatsal, eğik QR'lar); kaçırılan QR'ların çoğu bu türdendir.

Hızlandırıcılı ve yalnız CPU karşılaştırması (aynı kart, aynı test seti; CPU'da aynı ONNX model kayan noktada,
onnxruntime ile 4 A53 çekirdeğinde, `src/degerlendir.py --cpu`):

| | C7x/MMA (TIDL, INT8) | Yalnız A53 CPU (kayan nokta) |
|---|---|---|
| mAP@0.5 | 0,7086 | 0,7235 |
| mAP@0.5:0.95 | 0,3388 | 0,3129 |
| Model gecikmesi ort. (ms) | 14,11 | 667,61 |
| FPS, yalnız model | 70,9 | 1,50 |
| FPS, uçtan uca | 45,3 | 1,48 |

Hızlandırıcı modeli yaklaşık 47 kat hızlı çalıştırır; INT8'e geçişte mAP@0.5 0,015 düşer.

Doğrulama setinde (100 görüntü, 266 QR; eğitimde kullanılmadı) ölçülen değerler:

| | Kayan nokta (PyTorch) | INT8 (TIDL, `model/` altındaki dosyalar) |
|---|---|---|
| mAP@0.5 | 0,999 | 0,9996 |
| mAP@0.5:0.95 | 0,735 | 0,676 |
| precision / recall (güven ≥ 0,5) | | 0,996 / 0,993 |

- Kayan nokta: eğitim sonunda Colab'da mmdetection'ın COCO değerlendirmesi (`training/`).
- INT8: repodaki `model/` dosyalarıyla, `src/degerlendir.py` ile, TIDL'in PC'deki bire bir benzetiminde ölçüldü.
  Model, uygulamadaki güven eşiğiyle (0,3, `model/model.prototxt`) derlendiği için 0,3'ün altındaki kutular hiç
  çıkmaz; mAP@0.5:0.95'in bir kısmı bu yüzden düşer. INT8'e geçişte QR'ı bulma başarısı (mAP@0.5) değişmemiş,
  fark kutunun ne kadar tam oturduğunda (mAP@0.5:0.95) kalmıştır.


## Demo videosu

[https://youtu.be/SDxZADeG180](https://youtu.be/SDxZADeG180)

Solda düzeneğin dış çekimi, sağda aynı anda alınan ekran kaydı (uygulama görüntüsü ve okunan QR metinleri) yan
yana konmuştur. Tek çekimdir; zamanda kesme, birleştirme ya da hızlandırma yoktur. Telefon görüntüsüne yalnızca
titreşim azaltma uygulanmış ve altyazı eklenmiştir. Videodaki QR kodları test setinde yoktur.

## Bu yarışmadaki katkı

Proje, takımın TEKNOFEST Savaşan İHA yarışmasında yaptığı QR okuma görevinden türetilmiştir. Bu yarışma süresinde:

- QR tespit modeli, T3 Gemstone O1'in hızlandırıcısına uygun YOLOX-tiny-lite mimarisiyle kendi veri setimizle yeniden eğitildi.
- Model TIDL ile INT8'e derlendi; tamamı C7x/MMA'da çalışacak şekilde ayarlandı (16 bit katman seçimi, YOLOX meta mimarisi).
- **IMX477'nin karta tanıtılması.** Referans imajda, T3 paket deposunda ve camera-isp-sdk'nın hazır paketinde IMX477
  sürücüsü yoktu; kamera takılıyken kart onu görmüyordu. Yaptıklarımız:
  - Kartın çekirdek kaynağından ([t3gemstone/linux](https://github.com/t3gemstone/linux), commit `53c028f880`,
    `6.12.24-ti`) çekirdeği bir kez tam derleyip IMX477 sürücüsünü (`imx477.ko`) buna göre derledik; `vermagic` ve
    bağımlılıklarını kartın modülleriyle karşılaştırdık, `/lib/modules/6.12.24-ti/updates/`'e kurduk.
  - CSI0 için `k3-am67a-t3-gem-o1-csi0-imx477.dtbo` overlay'ini açtık; sensör açılışta tanındı
    (`imx477 5-001a: Device found is imx477`), CSI2RX bağlantısı ve RAW yakalama doğrulandı.
  - ISP: camera-isp-sdk ile IMX477 sensör tanımı ve DCC ayar dosyalarını kurduk, tiovxisp GStreamer eklentisini
    sensör tanımlarını okuyacak şekilde yeniden derledik. İlk görüntü çok karanlıktı; sebebi gamma tablosunun düz
    bir doğru olmasıydı, TI'ın gamma eğrisiyle değiştirince görüntü doğal hale geldi.
  - IMX477'nin T3 Gemstone O1'de doğrulanan desteğini camera-isp-sdk'ya katkı olarak gönderdik ve kabul edildi
    ([t3gemstone/camera-isp-sdk#1](https://github.com/t3gemstone/camera-isp-sdk/pull/1)).
  - Gamma düzeltmesini, sürücüyü ve yamalı tiovxisp eklentisini içeren, kartımızda çalışan dosyaların aynısı
    `src/kamera/` altındadır; `kurulum.sh` bunları kurar.
  - Sonuç: kamera → CSI2RX → VPAC ISP → ölçekleyici → uygulama hattı 1920×1080 50 fps'te çalışıyor.
- Kart üzerinde çalışan uygulama yazıldı: aynı QR'ın her karede yeniden okunmaması için kutuların kareler arasında
  eşlenmesi, arka planda zbar ile okuma, hedef vuruş alanı ve
  kilitlenme dörtgeni çizimi, Türkçe karakterli QR metinlerinin ekrana doğru yazılması (OpenCV FreeType), tarayıcıdan canlı izleme.
- Kartta adım adım süre ölçümleriyle darboğazlar bulundu ve giderildi (ör. QR çözmenin ve JPEG kodlamanın ayrı iş parçacıklarına alınması).

## Kullanılan yapay zekâ araçları

Geliştirmede yapay zekâ asistanı olarak Anthropic Claude (Claude Code) kullanıldı. Kullanım alanları: kodun (kamera
uygulaması, değerlendirme ve kurulum betikleri, TIDL derleme betiği) yazılması ve gözden geçirilmesi; IMX477
sürücüsünün karta tanıtılmasında hata ayıklama. Model eğitimi, veri setinin hazırlanması, donanım düzeneği ve tüm kontroller ile kararlar takım tarafından yapıldı.

## Takım ve lisans

- **Takım:** Çelebi_AI
- **Takım Kaptanı:** (doldurulacak)
- **Üyeler:** (doldurulacak)
- **Danışman:** (doldurulacak)
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - [TI edgeai-tensorlab](https://github.com/TexasInstruments/edgeai-tensorlab) `r11.0` / edgeai-mmdetection
    (eğitim kodu): BSD-3-Clause (TI); temeli OpenMMLab mmdetection: Apache-2.0
  - `yolox_tiny_lite_416x416_20220217` başlangıç ağırlıkları, [TI edgeai-modelzoo](https://github.com/TexasInstruments/edgeai-modelzoo): BSD-3-Clause (TI)
  - [TI edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools) `11_00_06_00` (TIDL derleme): TI Text File License
  - onnxruntime: MIT; TIDL ile gelen sürümü ve t3-gem-o1-edgeai paketi: TI'ın paketlerle dağıttığı lisanslar
  - ZBar (libzbar0, LGPL-2.1) ve pyzbar (MIT)
  - OpenCV (Apache-2.0), NumPy (BSD-3-Clause)
  - [camera-isp-sdk](https://github.com/t3gemstone/camera-isp-sdk) (`src/kamera/` paketindeki araç ve ayarlar): Apache-2.0
  - TI edgeai-gst-plugins (`src/kamera/libgsttiovx*`, camera-isp-sdk yamasıyla derlendi): TI Text File License
  - IMX477 çekirdek sürücüsü `src/kamera/imx477.ko`: GPL-2.0; kaynağı camera-isp-sdk `sensors/imx477/driver/`,
    t3gemstone/linux `53c028f880` çekirdeğine karşı derlendi
  - Eğitim veri seti: Roboflow [`bs-workspace-6msz0/qr-srhem-vb9hp`](https://universe.roboflow.com/bs-workspace-6msz0/qr-srhem-vb9hp) sürüm 2: CC BY 4.0
  - Test veri seti (`test-seti/`): Roboflow [`bs-workspace-6msz0/qr-code-ee1km-74faj`](https://universe.roboflow.com/bs-workspace-6msz0/qr-code-ee1km-74faj)
    sürüm 2, doğrulama bölmesi: CC BY 4.0. Değişiklikler: alınan 200 görüntüden insan görünen 26'sı çıkarıldı, 9 etiket düzeltildi, dosyalar
    yeniden adlandırıldı (`test-seti/README.md`)
