# TAMGA: Hava Savunma İçin Uç Cihazda Gerçek Zamanlı Dron Tespiti

Kamera görüntüsündeki dronları T3 Gemstone O1 üzerinde, internetsiz ve gerçek zamanlı olarak tespit edip işaretleyen (tamga vuran) bir uç yapay zekâ uygulaması. Model kartın C7x hızlandırıcısında 8 bit (TIDL) çalışır.

## Problem ve kullanım senaryosu

Küçük dronlar (birkaç yüz gram – birkaç kilogram) alçak irtifada, yavaş ve küçük göründükleri için radarla zor yakalanır; elektro-optik kamera ucuz ve pasif bir tamamlayıcıdır. Kamera görüntüsünde gökyüzündeki dronu kuş, uçak ve helikopterden ayırıp işaretlemek gerekir.

Uçta çalışmanın gerekçeleri:
- **Bağlantısız çalışma:** sahada (sınır, tesis çevresi, tatbikat alanı) internet ya da güvenilir veri bağlantısı olmayabilir; karıştırma altında bağlantı kesilebilir.
- **Gecikme:** tespitin onlarca milisaniyede gelmesi gerekir; görüntüyü buluta gönderip yanıt beklemek bunu karşılamaz.
- **Gizlilik ve bant genişliği:** ham video dışarı çıkmaz, yalnız tespit kutuları paylaşılır.
- **Güç ve boyut:** küçük, düşük güçlü bir kart; direğe, araca ya da taşınabilir bir gözetleme düzeneğine takılabilir.

## Donanım düzeneği

[Kullanılan kamera, mikrofon ya da sensör, model adı, bağlantı şekli (MIPI CSI, USB, I2C, kart üstü sensör vb.).]

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (requirements.txt, apt.txt, varsa model dosyalarının indirilmesi ve kurulum.sh)
[komutlar]

# Uygulamayı çalıştırma
[komut]

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim tamga
```

## Model

- **Mimari:** TI `yolox_nano_lite` (ReLU'lu, TIDL'e tamamen uyan YOLOX-nano), giriş 640×640, tek sınıf `dron`. Daha büyük `yolox_s_lite` de eğitilip kartta denendi; 8 bit nicemlemede belirgin kayıp verdiği (mAP@0,5 0,545 → 0,477) ve 3 kat yavaş olduğu için seçilmedi (bkz. Sonuçlar).
- **Model biçimi:** ONNX (opset 11) + TIDL derleme çıktısı (`model/artifacts/`). Giriş BGR 0–255, oran korunarak sol-üst letterbox (dolgu 114); çıkış `dets [1,N,5]` (x1,y1,x2,y2,skor) + `labels [1,N]`; kod çözme ve NMS modelin içinde (TIDL OD meta-mimari, `CODE_TYPE_YOLO_X`).
- **Model dosyaları:** `model/` altında: `model.onnx` (9 MB), `model.prototxt` (TIDL nesne tespiti meta-mimarisi), `model_bilgisi.json` (ön işleme ve eşikler), `artifacts/` (AM67A için TIDL derleme çıktısı). İndirme gerekmez.
- **Görev türü:** nesne tespiti (tek sınıf)
- **Başarım metriği ve gerekçesi:** **mAP@0.5**. Nesne tespitinde yerleşik ölçüt; hem kaçırılan dronları hem yanlış alarmları skor sırasına göre cezalandırır. Uzaktaki dronlar 10–30 piksel olduğundan daha sıkı IoU eşikleri (0,75) etiket kutusundaki birkaç piksellik farkı aşırı cezalandırır. `sonuc.json`'da ek olarak mAP@0.5:0.95, 0,3 skor eşiğinde precision/recall ve **dronsuz karelerde yanlış alarm oranı** (hava savunmada pratik önemi olan ölçüt) raporlanır.
- **Eğitim verisi:** 100.464 görüntü, COCO biçiminde kutu etiketleri:
  - **Seraphim Drone Detection Dataset** (Hugging Face `mintartem/seraphim-drone-detection-dataset`, CC BY 4.0): 23 açık setin birleşimi, 81.983 dronlu görüntü.
  - **Open Images V7** (Google; görüntüler CC BY 2.0): 9.851 **dronsuz** görüntü (kuş, uçak, helikopter, bulutlu ya da boş gökyüzü). Dron, insan ve çizim etiketli görüntüler ile başlığında "drone" geçenler elendi. Görüntü başına yazar ve lisans listesi: [doldurulacak: `ATIF.csv` bağlantısı].
  - **Sentetik küçük dron** (8.630): Seraphim'den kırpılan dronlar (8–40 piksel), Open Images gökyüzü görüntülerine yumuşak kenarla yapıştırıldı; parlaklık uyumu, bulanıklık ve JPEG sıkıştırma uygulandı.
  - **Kayıt (epoch) seçimi için dağılım-dışı doğrulama:** DUT Anti-UAV'ın sahneye göre yeniden bölünmüş 800 küçük dronlu karesi + eğitimde olmayan 340 dronsuz kare. DUT'un kendi bölmesi sızıntılı olduğu (doğrulamanın %84'ü eğitimde) ve lisansı görüntüleri açıkça kapsamadığı için DUT eğitimde kullanılmadı; Seraphim'e benzeyen kareler de çıkarıldı.
- **Test verisi:** `test-seti/` = **Halmstad Drone Detection Dataset** (Svanström vd., Zenodo 5500576, CC0) görünür ışık videolarından **500 kare** (640×512): 336 dronlu (112 video × 3 kare) + 164 dronsuz (uçak, kuş, helikopter). YOLO biçimi ([Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)). Eğitim verisinden **farklı kaynak**: Halmstad videolarından hiçbir kare eğitime ya da kayıt seçimine girmedi; 83 binlik eğitim setiyle görüntü parmak izi karşılaştırmasında dronlu karelerde eş bulunmadı. (Seraphim'in kendi test bölmesi kullanılmadı: görüntülerinin %6'sının eğitimde birebir, %24'ünün çok yakın eşi var.)
- **Eğitim süreci:** TI'ın COCO ön-eğitimli `yolox_nano_lite_416x416` ağırlığından iki aşamalı **ince ayar**, TI `edgeai-mmdetection` (mmdet 3.3, PyTorch 2.4) ile: (1) Seraphim üzerinde 640 girişle 1 tur; (2) Seraphim + dronsuz + sentetik küçük dron verisiyle 9 tur (yığın 16, lr 0,0025 kosinüs, mosaic + RandomAffine ölçek 0,25–1,5, son 2 tur mosaic'siz; Google Colab L4 GPU). Kayıt seçimi dağılım-dışı doğrulama setine (DUT Anti-UAV, sahneye göre bölünmüş, + görülmemiş dronsuz kareler) göre yapıldı. Ayar dosyaları `training/` altında.
- **Hızlandırıcıya derleme:** TI `edgeai-tidl-tools` 11_00_00_00 (AM67A), `c7x_firmware_version` 11_00_00_00; ONNX Runtime `TIDLCompilationProvider`. **Karma hassasiyet:** ağ 8 bit, tespit başının üç çıkışı 16 bit (`advanced_options:output_feature_16bit_names_list`). Kalibrasyon: doğrulama setinden 12 kare × 12 tur. Kod çözme ve NMS de hızlandırıcıda (OD meta-mimari, `CODE_TYPE_YOLO_X`, eşik 0,01). Derleme betikleri `training/` altında.
- **Hızlandırıcıda / CPU'da çalışan kısım:** ağın 305 düğümünün **tamamı** tek alt grafik olarak C7x'te çalışır (kartta doğrulandı). CPU'da yalnız JPEG çözme, yeniden boyutlandırma/dolgu ve kutuların özgün ölçeğe çevrilmesi kalır. Önemli ayar: TIDL çıkarım oturumu ONNX Runtime grafik eniyilemesi **kapalı** (`ORT_DISABLE_ALL`) açılmalı, yoksa oturum açılırken çöker.
- **Hazır model kullanıldıysa:** başlangıç ağırlığı TI `edgeai-modelzoo` COCO `yolox_nano_lite_416x416` (TI, [doldurulacak: lisans teyidi]).

## Sonuçlar

[`olcum/calistir.py` ile `test-seti/` üzerinde elde edilen sonuçlar (`sonuc.json`).]

| | Değer |
|---|---|
| [Başarım metriği] | |
| FPS | |
| Gecikme ortalama / p95 (ms) | |

[Varsa hızlandırıcılı ve yalnız CPU çalışmanın karşılaştırması: hız kazanımı, doğruluk farkı ve nedenleri.]

## Demo videosu

[YouTube bağlantısı (liste dışı ya da herkese açık); aynı bağlantı başvuru formunda da paylaşılır. 30–90 saniye uzunluğunda, kesintisiz ve kurgusuz canlı çalışma çekimi olmalıdır. Kart, düzenek ve modelin gerçek bir ortamda gerçek zamanlı çalışması anlaşılır biçimde gösterilmeli; test verisi olarak sunulan içeriğin modelin başarımında avantaj yaratmadığı gösterilmelidir. Anlatım ya da altyazı eklenebilir.]

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): araştırma, kod ve belge taslakları, derleme/değerlendirme betiklerinin hazırlanması. Tüm çıktılar takım tarafından gözden geçirilip kart üzerinde denenmiştir.

## Takım ve lisans

- **Takım:** tamga (bireysel katılım)
- **Takım Kaptanı:** dwifk0
- **Üyeler:** dwifk0
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** [adı, kaynağı, lisansı]
