# YouthX · Adaptif kumaş kalite kontrolü

YouthX, IMX477 kameradan alınan kumaş görüntülerini Gemstone O1 üzerinde işler. Operatör, canlı görüntünün yanında modelin incelediği kareyi ve işaretlediği kusur bölgesini görür.

## Problem ve kullanım senaryosu

Kumaşta delik ve boya izlerini üretim sırasında göstermek için görüntüler kartta işlenir. Kamera verisi yerel kalır ve bağlantı kesilse de denetim sürer. Canlı panel görsel uyarı verir. Motorlu hat için geliştirilen hız ve duruş denetimi simülasyonda sınandı.

## Donanım düzeneği

Mevcut Gemstone O1 üzerinde Raspberry Pi HQ Sony IMX477 kamera CSI0'a bağlı. Kamera 1920×1080 RG12 aygıtını açılışta `/dev/video-imx477-cam0` olarak sunar. Lens, çekiş silindiri, makara gergisi, motor sürücüsü, encoder ve acil duruşun fiziksel deneyleri bekliyor. [Donanım ve kalibrasyon](docs/README.md).

## Kurulum ve çalıştırma

Jüri referans ortamı T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve `t3-gem-o1-edgeai` 11.0 paketidir. Değerlendirme bu ortamdaki Python ve NumPy ile çalışır. IMX477 kamera uygulamasını derlemek için `make` ve bir C derleyicisi gerekir. Kurulum tamamlandıktan sonra çıkarım çevrimdışı çalışır. [Kartı hazırlama rehberi](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/getting-started)

Depodaki `baseline.npz` ile canlı kamera komutu ve jüri testinin varsayılan koşusu aynı sınıflandırıcıyı kullanır. Kamera ve yerel çıkarım Gemstone Desktop Ubuntu 22.04 üzerinde denendi. Referans ortamda kart doğrulaması bekliyor.

```bash
cd takimlar/youthx
make test
PYTHONPATH=src python3 -m youthx.run --scenario defect --log runs/sim-defect.jsonl
PYTHONPATH=src python3 -m youthx.run --scenario stall --log runs/sim-stall.jsonl
./degerlendir.sh

# Yalnız Gemstone üzerinde, motor kumandası kullanılmadan
make camera
PYTHONPATH=src python3 -m youthx.run --source camera --frames 120 --log runs/camera-smoke.jsonl
```

Gemstone üzerinde, repo kökünden jüri koşusu:

```bash
sudo python3 olcum/calistir.py --takim youthx
```

### Videodaki renkli denetim paneli

Kartın masaüstü oturumunda Python 3.10, GTK 3, PyGObject, make ve C derleyicisi gerekir. Takım klasöründe aşağıdaki komutlarla renk modelini kurup sınayın. İlk iki komut kurulum içindir. Son iki komut çevrimdışı çalışır.

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r model/dual/requirements.txt
.venv/bin/python model/dual/check.py
PATH="$PWD/.venv/bin:$PATH" ./scripts/denetim.sh --pair --models "$PWD/model" --roi 58 8 160 164
```

Kontrol betiği 48 sentetik gri görüntüyü RGB biçimine dönüştürür ve ağın kararlarını sayar. Görüntülerde delik ve boya türleri ayrı etiketlenmediği için bu koşu yalnızca ağın çalışmasını sınar. Jüri betiğindeki F1, aşağıda açıklanan ikili sınıflandırıcıya aittir.

Kamera önizlemesinde 320×180 piksel içinden seçilen alanı kendi düzeneğinize göre ayarlayın. [Önizleme](scripts/onizle.sh) ile temiz kumaş ve boş düzenek için üçer farklı referans kaydedin. Önizlemeyi kapatıp paneli açın. Sol tarafta canlı akış, sağda incelenen kare görünür. **Sonucu tut** kararı ve ilgili kareyi sabitler. **HATA** etiketi bir kusur adayını gösterir. Yüzey belirsizse kumaşı düzleştirip yeniden gösterin.

[Color v2](training/PAIR.md) modelinde DINOv2-S/14 kodlayıcısı, 196×196 RGB girişten 14×14 bölge çıkarır. Dört kanal delik, koyu boya, renkli iz ve yabancı nesneyi puanlar. Takımın etiketlediği 351 gerçek fotoğraf ve eğitim verisinden türetilen 480 örnekle doğrusal katmanlar eğitildi. INT8 ONNX ağı ve ek genel kusur denetimi O1 CPU’sunda çalışır. [Model ve eşikler](model/dual/) ile [genel kusur ağırlıkları](model/stop-v2/) depodadır. Özel eğitim fotoğrafları ile düzeneğe özgü referanslar yerel tutulur.

### Mac simülasyonu

Mac'te [simulasyon.command](scripts/simulasyon.command) dosyasını Finder'dan açın veya bu klasörde `./scripts/simulasyon.command` çalıştırın. Başlatıcı uygulamayı yerel tarayıcıda açar. Python 3, NumPy ve Pillow gerekir. Paketler eksikse bir sanal ortam kullanın:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy Pillow
./scripts/simulasyon.command
```

**Taramayı başlat** ile yağ, küçük kesik, büyük yırtık ve sprey boyanın sırasıyla kameradan geçmesini deneyin. Her duruşta hasarlı numuneyi değiştirin, kumaşı geri alın, yeniden taramayı onaylayın ve taramayı başlatın. Temiz kumaş ve kumaş yok senaryoları menüden seçilebilir. Kamera FPS değerini kademeli düşürerek hız sınırlamasını izleyin. Ani kare kaybı veya büyük encoder sıçraması duruşu tetikleyebilir.

Sentetik RGB kareler, renkli önizlemedeki kumaş tanıma ve kusur inceleme kodundan geçer. Simülatör hedef kumaş kaybını ve kusur kutularını ortak hareket denetleyicisine bağlar. Motor, encoder ve kare zamanları simüle edilir. Gemstone kamera, model başarımı, motor fren mesafesi ve gecikme ölçümleri için fiziksel koşu gerekir. **Testleri çalıştır** düğmesi veya `./scripts/simulasyon.command --check` 12 senaryoyu doğrular.

## Model

### Jüri betiğinin ölçtüğü ikili sınıflandırıcı

- **Mimari:** 128×128 örneklenmiş ROI üzerinde 8×8 bölge ve üç parlaklık/kontrast özelliği. Her bölgeyi bir eğitilmiş lojistik sınıflandırıcı puanlar. Görüntü skoru en yüksek bölge skorudur.
- **Model biçimi:** Aynı ağırlıkların [ONNX](model/baseline.onnx) ve [NumPy](model/baseline.npz) sürümleri.
- **Görev türü:** Temiz/kusurlu görüntü sınıflandırması. En yüksek skorlu bölgenin yeri tanılama günlüğüne yazılır.
- **Başarım metriği ve gerekçesi:** Kusurlu kareler pozitif sınıftır. F1, yanlış kusur uyarılarını ve gözden kaçan kusurları birlikte hesaba katar. Precision ve recall ayrıca raporlanır.
- **Eğitim verisi:** Tekrarlanabilir 400 sentetik dokulu örnek. Gerçek kumaş numuneleri eklendiğinde fiziksel makara/numune bazında ayrım uygulanır.
- **Test verisi:** Eğitimden farklı tohumlarla üretilen 48 sentetik PGM dosyası. [Test seti](test-seti/README.md).
- **Eğitim süreci:** [Eğitim ve veri hazırlığı](training/README.md).
- **Hızlandırıcıya derleme:** `training/compile_tidl.py`, Gemstone J722S ile uyumlu TI x86_64 derleme ortamına ve temsil edici kalibrasyon örneklerine ihtiyaç duyar. TIDL artefaktları ve hızlandırıcı sonucu henüz üretilmedi.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Mevcut testte kamera ön işlemesi, bölge modeli ve karar Gemstone CPU’sunda çalıştı. TIDL hedefinde ön işleme ve karar CPU’da kalır. Modelin hızlandırıcıya aktarımı derleme günlüğünden doğrulanacak.

## Sonuçlar

Gemstone’da yapılan geliştirme testleri:

| Test | Gözlem |
|---|---|
| Canlı kamera ve yerel çıkarım | 120 kare, yaklaşık 50 işlenen FPS, yakalamadan skora p95 yaklaşık 11 ms |
| Sentetik test seti | F1 0,8293, precision 1,00, recall 0,7083 |
| Kusur simülasyonu | `DEFECT_STOP`, hız sıfırlandı |
| Kare kesintisi simülasyonu | `FAULT_STOP`, hız sıfırlandı |

Canlı testte motor kullanılmadı. Sentetik metrikler gerçek kumaş başarımını ölçmez. FPS ve gecikme kamera ve NumPy denemesine aittir.

## Demo videosu

[YouthX · Gemstone O1 ile kumaş kusuru tespiti (YouTube, 52 saniye)](https://www.youtube.com/watch?v=4L5zXOLd4q0)

Tek çekimde O1 kartı, IMX477 kamera, kumaş düzeneği ve canlı tespit ekranı gösteriliyor. Kişisel verileri korumak için yüzler bulanıklaştırıldı ve ses yerine altyazı eklendi.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Depo çevrimdışı çıkarım, adaptif hız kontrolü, encoder eşlemesi, duruş simülasyonu, model eğitimi ve değerlendirme kodunu içerir.

## Kullanılan yapay zekâ araçları

OpenAI Codex, yazılımın oluşturulması ve kart üzerindeki geliştirme testlerinde kullanıldı.

## Takım ve lisans

- **Takım:** YouthX.
- **Lisans:** [MIT](LICENSE).
- **Veri ve ağırlıklar:** Depodaki sentetik örnekler ve bu örneklerle eğitilen ağırlıklar bu proje kapsamında üretilmiştir.
- **Bağımlılıklar:** NumPy BSD-3-Clause, ONNX ve ONNX Runtime Apache-2.0 ve MIT, Pillow HPND. TI Edge AI bileşenleri üretici koşullarına tabidir.
- **Renk modeli:** [Meta DINOv2-S/14](https://huggingface.co/facebook/dinov2-small), [Apache-2.0](model/dual/LICENSE). [Dönüştürme ve kaynak bildirimi](model/dual/NOTICE).
- **Panel ve eğitim araçları:** GTK 3 ve PyGObject (LGPL), PyTorch (BSD-3-Clause), Transformers ve OpenCV 4.5+ (Apache-2.0). Önceki deneylerde kullanılan Ultralytics YOLO11 (AGPL-3.0) ağırlıkları teslim paketine dahil değildir.
