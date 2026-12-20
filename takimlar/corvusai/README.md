# CorvusAI – Orman Yangını Erken Uyarı (Duman ve Ateş Tespiti)

T3 Gemstone O1 kartına bağlı kameradan gelen görüntüde duman ve ateşi kartın NPU'sunda (C7x/MMA, TIDL) gerçek zamanlı tespit eden, internet gerektirmeyen bir erken uyarı sistemi.

## Problem ve kullanım senaryosu

Orman yangınlarında ilk dakikalar belirleyicidir: duman erken fark edilirse müdahale küçük bir alanla sınırlı kalır. Gözetleme kuleleri ve direklere yerleştirilen kameralar bu iş için uygundur, ancak görüntülerin sürekli bir sunucuya gönderilip orada işlenmesi ormanlık alanlarda pratik değildir:

- **Bağlantı:** Ormanlık ve dağlık bölgelerde mobil şebeke zayıf ya da yoktur; sürekli video aktarımı için gereken bant genişliği çoğu zaman bulunmaz.
- **Gecikme ve dayanıklılık:** Uçta çalışan sistem, bağlantı koptuğunda da tespit yapmaya devam eder; dışarıya yalnızca küçük bir alarm mesajı göndermek yeterlidir.
- **Enerji:** Kart düşük güçle çalışır; güneş paneli ve akü ile beslenen bir direk için uygundur.
- **Gizlilik:** Görüntüler kameranın bulunduğu yerden çıkmaz.

Sistem her karede duman (`duman`) ve ateş (`ates`) kutuları üretir. Tek karelik hatalı tespitlerin alarm üretmemesi için **zamansal doğrulama** uygulanır: son 10 karenin en az 6'sında tespit varsa alarm verilir.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S): 4× Arm Cortex-A53 CPU, C7x DSP + MMA derin öğrenme hızlandırıcısı (NPU).
- **Kamera:** Logitech C922 Pro Stream, **USB** üzerinden bağlı (UVC, MJPG). Canlı demoda 1280×720 kullanıldı.
- **Ağ:** Kartın Wi-Fi modülü ve takılı 2,4/5 GHz harici esnek anten (Molex 146153). Ağ yalnızca canlı görüntüyü bir tarayıcıda izlemek için kullanılır; tespit kartın üzerinde yapılır.
- **Güç:** Kartın kendi güç adaptörü. Kamera takılıyken bilgisayarın USB portundan besleme yetersiz kaldığı için adaptör kullanılmalıdır.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (requirements.txt, apt.txt, varsa model dosyalarının indirilmesi ve kurulum.sh)
git clone https://github.com/huseyinmrt/challenge-01.git
cd challenge-01
# Ek kurulum gerekmez: kullanılan paketler (onnxruntime-tidl, python3-numpy, python3-opencv)
# t3-gem-o1-edgeai ile birlikte gelir. apt.txt yalnızca sürümleri sabitler, requirements.txt
# bilerek boştur. Model dosyaları repodadır (takimlar/corvusai/model), indirme gerekmez.

# Uygulamayı çalıştırma (canlı demo; kamera /dev/video0 değilse --kamera ile verin)
sudo su
source /opt/t3-edgeai-env
python3 takimlar/corvusai/src/kart_kamera.py --model-dizini takimlar/corvusai/model \
    --kamera /dev/video0 --genislik 1280 --yukseklik 720
# Aynı ağdaki bir bilgisayarda tarayıcıdan: http://<kartın-ip-adresi>:8080
# (görüntüye çift tıklayınca tam ekran olur)

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim corvusai
```

Kameranın hangi aygıt olduğu `grep -H . /sys/class/video4linux/video*/name` ile görülebilir. Kamera kart açıldıktan sonra takılırsa `video0`/`video1` kartın video kodlayıcısına (Wave5 VPU) verildiği için kamera `video2` olur. Canlı demonun diğer ayarları: `--esik-duman` (0,50), `--esik-ates` (0,35), `--pencere` (10), `--gerekli` (6), `--yayin-kalite` (55), `--yayin-fps` (8), `--port` (8080). Ayrıntılar: [src/README.md](src/README.md).

## Model

- **Mimari:** YOLOX-tiny-lite (TI'ın gömülü sistemlere uyarlanmış YOLOX-tiny sürümü), ~5 milyon parametre, giriş boyutu 416×416, 2 sınıf (duman, ateş).
- **Model biçimi:** ONNX (`model/model/model.onnx`) + TIDL ile derlenmiş NPU ağı (`model/artifacts/`), **16-bit** nicemleme.
- **Model dosyaları:** `model/` altında (34 MB); indirme gerekmez.
- **Görev türü:** Nesne tespiti.
- **Başarım metriği ve gerekçesi:** **mAP@0.5** (sınıf başına COCO 101 noktalı AP'nin ortalaması, IoU ≥ 0,5). Nesne tespiti için standart metriktir ve D-Fire veri setinin yayınlarında da kullanılır; böylece sonuç başka çalışmalarla karşılaştırılabilir. Dumanın sınırları belirsiz olduğu için daha katı IoU eşikleri (ör. 0,75) etiketleyiciden etiketleyiciye değişen kenar farklarını cezalandırır; 0,5 eşiği "doğru yerde duman/ateş bulundu mu" sorusunu ölçer. Erken uyarıda asıl önemli olan görüntü düzeyindeki karar olduğu için ek olarak **yangın görüntüsünü yakalama oranı** ve **boş görüntüde yanlış alarm oranı** da raporlanır (`sonuc.json` → `ek_metrikler`).
- **Eğitim verisi:** [D-Fire](https://github.com/gaiasd/DFireDataset) (21.527 görüntü; duman ve ateş kutuları, YOLO biçiminde normalize koordinatlar; CC0 1.0). Yalnızca D-Fire **train** bölümü (17.221 görüntü) kullanıldı ve görüntü bazında %90 eğitim (15.499) / %10 doğrulama (1.722) olarak bölündü (seed 0). Etiketler ModelMaker için COCO JSON biçimine çevrildi (`training/yolo2coco.py`).
- **Test verisi:** `test-seti/` içinde 500 görüntü (246 boş, 254 duman/ateş içeren; 256 duman, 275 ateş kutusu), [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)'ne uygun nesne tespiti biçiminde (`siniflar.txt`, `goruntuler/`, YOLO etiketli `etiketler/`). Görüntüler D-Fire'ın ayrı **test** bölümünden (4.306 görüntü) sabit tohumla (seed 0) rastgele seçildi; bu bölüm eğitimin ve doğrulamanın hiçbir aşamasında kullanılmadı. Kişisel veri içerebilecek 25 görüntü (yakın planda insan, okunabilir plaka) elle ayıklandı. Ayrıntılar: [test-seti/README.md](test-seti/README.md).
- **Eğitim süreci:** TI edgeai-modelmaker (edgeai-tensorlab, T3 fork'u) ile Windows 11 + WSL2 üzerinde, NVIDIA RTX 4060 Laptop GPU'da. COCO'da önceden eğitilmiş `yolox_tiny_lite_416x416` ağırlıklarından başlanarak (transfer öğrenme) 30 epoch, batch 8, SGD, öğrenme oranı 0,001; yaklaşık 2 saat 20 dakika. Son doğrulama mAP@0.5 = 0,729. Betikler, ayarlar ve adım adım komutlar: [training/README.md](training/README.md).
- **Hızlandırıcıya derleme:** ModelMaker'ın derleme adımı (TIDL araçları 11.00, hedef AM67A), `tensor_bits: 16`, `detection_threshold: 0.05`, kalibrasyon için eğitim setinden 16 görüntü. 16-bit, 8-bit'e göre test setinde +2,7 puan mAP@0.5 verdi; kartta NPU süresi ~13 ms'den ~29 ms'ye çıktı, bu da gerçek zamanlı çalışma için yeterli olduğundan 16-bit seçildi. Ayar dosyası: `training/config_derleme_16bit.yaml`.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Modelin **271 düğümünün 271'i** tek bir TIDL alt grafiği olarak C7x/MMA hızlandırıcısında çalışır (derleme çıktısı: "Offloaded Nodes - 271, Total Nodes - 271"); kutu çözme, eşikleme ve NMS dahil son işleme de TIDL'in tespit katmanında, hızlandırıcıdadır. CPU'da (Cortex-A53) yalnızca görüntünün okunması/JPEG çözülmesi, 416'ya oran korunarak küçültülüp 114 ile doldurulması, çıktı kutularının orijinal boyuta ölçeklenmesi, metrik hesabı ve canlı demoda çizim + tarayıcı akışı yapılır.
- **Hazır model kullanıldıysa:** Başlangıç ağırlıkları TI edgeai-modelzoo'daki COCO eğitimli `yolox_tiny_lite_416x416_20220217` modelidir (TI edgeai-yolox, Apache-2.0). Model D-Fire ile yeniden eğitildi, sınıf başlığı 2 sınıfa indirildi.

## Sonuçlar

`olcum/calistir.py` ile T3 Gemstone O1 kartında `test-seti/` üzerinde elde edilen sonuçlar (`sonuc.json`; `sudo python3 olcum/calistir.py --takim corvusai`, durum: `basarili`):

| | Değer |
|---|---|
| mAP@0.5 | **0,738** (duman 0,744 · ateş 0,732) |
| FPS | 14,51 |
| Gecikme ortalama / p95 (ms) | 45,68 / 47,88 |
| NPU çıkarım süresi ortalama / p95 (ms) | 28,91 / 29,19 |
| Yangın içeren görüntüyü yakalama (eşik 0,3) | %92,1 (254 görüntü) |
| Boş görüntüde yanlış alarm (eşik 0,3) | %1,2 (246 görüntüde 3) |
| Değerlendirme süresi | 40,4 sn (500 görüntü) |

FPS ve gecikme, diskten okuma ile ön/son işleme dahil uçtan uca değerlerdir; yalnızca modelin NPU'daki süresi ~29 ms'dir. Canlı demoda kamera görüntüsü 1280×720 iken ~10 FPS, 640×480 iken ~15–18 FPS elde edilir. Aradaki fark CPU'daki JPEG çözme, küçültme ve tarayıcıya akış maliyetidir; NPU süresi değişmez. Canlı demo sırasında kart yükü düşüktür: toplam CPU kullanımı ~%20, sıcaklık ~47 °C.

Hızlandırıcı seçimi için aynı model 8-bit olarak da derlenip denendi: NPU'da ~13 ms/görüntü, ancak mAP@0.5 yaklaşık 2,7 puan daha düşük. Model 271 düğümün tamamıyla hızlandırıcıda çalıştığından CPU'da yalnızca ön/son işleme kalır. `src/degerlendir.py --cpu` seçeneği modeli yalnız CPU'da çalıştırmayı destekler, ancak bu çalışmanın sayıları bu README'ye eklenmedi.

**Bilinen sınırlılıklar:** Kameraya çok yakın insan yüzü zaman zaman düşük-orta güvenle "duman" olarak algılanabilir. Bu nedenle sistem yüksekten, açık alana bakan bir kamera için tasarlanmıştır ve zamansal doğrulama tek karelik hataları bastırır. Drone görüntüleriyle yapılan denemelerde yoğun sis ve alçak bulutun zaman zaman duman olarak algılandığı görüldü; sıradaki adım modeli sis ve bulut örnekleriyle yeniden eğitmektir. Çok uzaktaki, gökyüzüyle karışan ince duman kaçırılabilir; küçük nesnelerde AP belirgin biçimde düşüktür (doğrulamada küçük/orta/büyük nesne AP'si 0,168 / 0,320 / 0,515).

## Demo videosu

Video bağlantısı: https://www.youtube.com/watch?v=XhLx_1l9nt0

Video tek parça ve kurgusuzdur: kartta komut çalıştırılır (modelin TIDL ile NPU'da çalıştığı ve 271/271 düğümün hızlandırıcıya verildiği terminalde görülür), kamera önce yangın olmayan bir ortamı gösterir (alarm yok), sonra **D-Fire'da bulunmayan** bir orman yangını görüntüsüne çevrilir; tespit kutuları, "Teyit x/10" sayacı ve "UYARI: YANGIN BELIRTISI" alarmı canlı olarak görülür. Test setindeki görüntüler videoda kullanılmamıştır.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Bu süreçte D-Fire verisinin hazırlanması, YOLOX-tiny-lite modelinin eğitimi, 16-bit TIDL derlemesi ve O1 üzerinde doğrulanması, değerlendirme betiği, zamansal doğrulamalı canlı demo uygulaması ve kişisel veriden ayıklanmış test seti hazırlanmıştır.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): Eğitim ve derleme ortamındaki kurulum hatalarının ayıklanması, değerlendirme (`src/degerlendir.py`) ve canlı demo (`src/kart_kamera.py`) betiklerinin yazımı, kart üzerindeki sorunların (kanal sırası, kamera gecikmesi, ağ) teşhisi ve dokümantasyonun hazırlanması. Tüm sonuçlar takım tarafından kartta çalıştırılarak doğrulanmıştır.

## Takım ve lisans

- **Takım:** CorvusAI
- **Takım Kaptanı:** cetindurancan
- **Üyeler:** cetindurancan, huseyinmrt, cambazeyupcan3-max
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - D-Fire veri seti – github.com/gaiasd/DFireDataset – CC0 1.0
  - YOLOX – Megvii (github.com/Megvii-BaseDetection/YOLOX) – Apache-2.0
  - YOLOX-tiny-lite COCO ön-eğitimli ağırlıkları – TI edgeai-yolox / edgeai-modelzoo – Apache-2.0
  - TI edgeai-tensorlab (edgeai-modelmaker, edgeai-mmdetection, edgeai-benchmark; T3 fork'u) – BSD-3-Clause (içerdiği mmdetection: Apache-2.0)
  - TIDL araçları ve onnxruntime-tidl – Texas Instruments (onnxruntime: MIT); kartta t3-gem-o1-edgeai ile gelir
  - PyTorch – BSD-3-Clause · OpenCV 4.5 – Apache-2.0 · NumPy – BSD-3-Clause
