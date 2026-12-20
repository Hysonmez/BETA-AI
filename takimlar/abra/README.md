# Engelsiz Rota | ABRA Gem

Engelsiz Rota, görme engelli bireyler için kaldırımdaki engelleri algılayıp T3 Gemstone O1 üzerinde yön önerileri üreten bir prototiptir.

## Problem ve kullanım senaryosu

Kaldırımda bir engelle karşılaştığımızda yola inmeden hangi taraftan geçebiliriz? Engelsiz Rota, kamera görüntüsünden yaya zeminini, araç yolunu ve engelleri ayırt eder. Göreli derinlik tahminini ve kartın IMU sensöründen alınan eğimi kullanarak yakın çevrenin kuş bakışı haritasını çıkarır.

DWA (Dynamic Window Approach) algoritması olası yolları karşılaştırır. Prototip düz ilerleme, hafif sola yönelme veya durma gibi önerileri ekranda gösterir. Sesli yönlendirme bir sonraki geliştirme hedefimizdir.

Görüntü işleme ve yön seçimi kartta gerçekleşir. Böylece sistem internet bağlantısı olmadan, görüntüleri bir sunucuya göndermeden çalışır.

## Donanım düzeneği

| Bileşen | Model ve bağlantı | Görevi |
|---|---|---|
| Kart | T3 Gemstone O1 (TI AM67A / J722S) | Modeli çalıştırır ve yönü belirler. |
| Kamera | Arducam AR0234, USB 3.0 (UVC), `/dev/video2` | 960 × 600 çözünürlükte, 30 FPS YUYV görüntü sağlar. |
| IMU | Kart üzerindeki ICM-20948, SPI (`/dev/spidev0.3`) | Eğim bilgisini sağlar. |
| Monitör | HDMI, isteğe bağlı | Canlı paneli gösterir. |
| Batarya | Harici güç kaynağı | Saha testinde kartı besler. |

Kamerayı yürüyüş yolunu ve yakındaki zemini görecek şekilde öne ve hafif aşağıya yöneltiyoruz.

![Önde Arducam kamera, batarya ve T3 Gemstone O1, arkada canlı yön önerisini gösteren monitör](docs/duzenek.jpg)

## Kurulum ve çalıştırma

T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve `t3-gem-o1-edgeai` 11.0 ortamında ek paket gerekmez. ONNX modeli ve TIDL derlemesi repoda bulunur. TIDL erişimi için değerlendirme ve demo komutlarında `sudo` kullanın.

```bash
git clone https://github.com/Furkann5454/challenge-01.git
cd challenge-01
pip install -r takimlar/abra/requirements.txt
```

**Test setini değerlendirmek için** repo kökünde aşağıdaki komutu çalıştırın. Bu adımda kamera gerekmez.

```bash
sudo python3 olcum/calistir.py --takim abra
```

**Canlı demo için** kamerayı bağlayın ve paneli başlatın. Karta bağlı bir cihazın tarayıcısında `http://<kart-ip>:8095` adresini açın.

```bash
sudo python3 takimlar/abra/src/kart_dwa_canli.py
```

HDMI kullanacaksanız kabloyu kart açıldıktan sonra takın. [Uygulama kılavuzu](src/README.md) HDMI, saha kaydı ve kayıtlı videoyla deneme adımlarını içerir.

## Model

Engelsiz Rota v04, **MobileNetV2 ve FPN** kullanır. Model 512 × 320 piksellik bir RGB görüntüden sekiz sınıflı anlamsal segmentasyon haritası ve göreli ters derinlik üretir. 2,27 milyon parametreli modelin omurgasını torchvision’ın ImageNet ağırlıklarıyla (`MobileNet_V2_Weights.IMAGENET1K_V2`, BSD-3-Clause) başlatıp ağın tamamını eğittik.

[ONNX modeli (opset 11)](model/model_v04.onnx) · [16 bit TIDL derlemesi](model/artifacts/) · [Girdi ve çıktı tanımları](model/model_bilgisi.json)

### Eğitim verisi ve yöntemi

Beş kaynaktan aldığımız 12.876 karenin 10.618’ini eğitim, 2.258’ini doğrulama için ayırdık. Piksel etiketlerini [sekiz ortak sınıfa](docs/veri_seti/esleme_tablosu.md) eşledik. Kampüste çektiğimiz iki videodan 193 kare seçip ön etiketleri CVAT’ta gözden geçirdik.

| Kaynak | Kare | İçerik | Lisans |
|---|---:|---|---|
| SANPO (Google Research) | 7.037 | Yaya bakış açısından şehir görüntüleri, segmentasyon ve derinlik | CC BY 4.0 |
| GOOSE | 4.150 | Arazi ve doğal zemin | CC BY-SA 4.0 |
| RTK (Road Traversing Knowledge) | 701 | Asfalt, parke ve toprak yollar | CC BY 4.0 |
| Cracks and Potholes in Road Images (DNIT) | 795 | Çukurlu yol yüzeyleri | CC BY 4.0 |
| ABRA Gem | 193 | Kampüs yolları | MIT |

Eğitim, PyTorch 2.5.1 ile tek RTX 3090 üzerinde 80 epoch sürdü (yaklaşık 45 dakika). AdamW, 0,001 öğrenme oranı ve 32 görüntülük gruplar kullandık. Segmentasyon için sınıf ağırlıklı çapraz entropi kullandık. SANPO karelerinde buna 0,5 katsayılı derinlik kaybını ekledik.

[Veri dağılımı](docs/veri_seti/ISTATISTIK.md) · [Eğitim betikleri](training/) · [Ayarlar](training/egitim/ayarlar.json) · [Doğrulama sonuçları](training/sonuclar_v04/degerlendirme.json)

### Test verisi ve başarı ölçütü

[Test seti](test-seti/README.md), eğitimde kullanılmayan `otonom_014_ham.avi` kampüs kaydından seçilen 197 JPEG görüntü ve bunlarla eşleşen 197 tek kanallı, 8 bit PNG maskeden oluşur. Görüntüler ve maskeler 960 × 600 pikseldir. [Kaynak tablosu](docs/test_seti_kaynaklari.csv) her karenin kayıttaki yerini ve maske bilgisini gösterir.

Segmentasyon başarısını **mIoU** ile ölçüyoruz. Her sınıf için tahmin ile etiketin kesişim alanını birleşim alanına bölüyor, test maskelerinde bulunan altı sınıfın ortalamasını alıyoruz. Böylece kaldırım kenarı gibi dar alanlar da geniş zeminlerle eşit ağırlık taşıyor. Belirsiz pikselleri (`255`) hesap dışında tutuyoruz.

### Kartta çalıştırma

ONNX modelini TI edgeai-tidl-tools `11_00_06_00` ile 16 bit olarak derledik. [Derleme betiği](training/tidl_derleme/derle.py) kalibrasyon için doğrulama bölümünden 12 görüntü ve 5 tekrar kullanır. [Derleme günlüğüne](training/tidl_derleme/v04_derle.log) göre modelin 124 düğümünün tamamı C7x/MMA hızlandırıcısında tek alt çizge olarak çalışıyor. ARM A53 çekirdekleri kamera okuma, ön işleme, IMU filtreleme, harita oluşturma, DWA, çizim ve kaydı yürütüyor.

## Sonuçlar

T3 Gemstone O1 üzerinde `olcum/calistir.py` ile 197 karenin tamamını TIDL kullanarak değerlendirdik.

| Ölçüt | Değer |
|---|---:|
| mIoU (6 sınıf) | %79,85 |
| Piksel doğruluğu | %95,65 |
| FPS | 8,88 |
| Ortalama gecikme | 112,60 ms |
| p95 gecikme | 115,27 ms |

Süreler ön işlemeyi ve model çıkarımını kapsar. İlk üç kareyi yalnızca süre hesabından çıkardık. `sonuc.json` dosyasındaki `ek_metrikler` alanında sınıf başına IoU ve `hizlandirici_kullanildi` bilgisi yer alır (TIDL için `1`, yalnızca CPU için `0`).

- Aynı 197 karede bilgisayarın CPU’su (%79,86) ve kartın 16 bit TIDL hızlandırıcısı (%79,85) arasındaki mIoU farkı 0,01 yüzde puandı.
- Kartta aynı 10 görüntü için ortalama model çıkarım süresi ARM A53 üzerinde 1.043 ms, C7x/MMA üzerinde 101 ms oldu. Modelin tüm katmanlarını hızlandırıcıda çalıştırmak yaklaşık 10 kat hız kazandırdı.
- Canlı demoda kamera, harita ve yön seçimi birlikte çalışırken saniyede yaklaşık 6,7 karar ürettik. Kameradan karara ortalama gecikme yaklaşık 230 ms oldu.

## Demo videosu

[Engelsiz Rota’nın canlı demosunu ve kampüs kaydını YouTube’da izle](https://youtu.be/ghsB0J6LktA)

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

- **Claude Code (Anthropic)** ile karttaki uygulamayı hızlandırdık, hata ayıkladık ve TIDL derleme, doğrulama ve değerlendirme betikleri ile belgeleri hazırladık.
- **ChatGPT ve Codex (OpenAI)** ile README, demo anlatımı ve altyazıları hazırladık. Ayrıca kare seçiminde, ön etiketlerin betiklerle düzeltilmesinde ve görüntü–maske eşleşmelerinin kontrolünde bu araçlardan yararlandık.

## Takım ve lisans

| Alan | Bilgi |
|---|---|
| Takım | ABRA Gem |
| Takım kaptanı | MMIRZA07 |
| Üyeler | MMIRZA07, Furkann5454, oguzhan-ozbay, sude-nur11, hanmehmet |
| Danışman | Yok |
| Takımın çalışmaları ve test seti | [MIT](LICENSE) |

Eğitim verilerinin kaynakları ve lisansları [atıf belgesinde](docs/veri_seti/LISANSLAR.md) yer alır.

| Üçüncü taraf bileşeni | Lisans |
|---|---|
| PyTorch, torchvision ve MobileNetV2 ağırlıkları, NumPy | BSD-3-Clause |
| ONNX, OpenCV | Apache 2.0 |
| ONNX Runtime | MIT |
| TI edgeai-tidl-tools içindeki [ti_common_utils.py](training/tidl_derleme/ti_common_utils.py) | BSD-3-Clause |
| GStreamer (HDMI çıkışı) | LGPL |
