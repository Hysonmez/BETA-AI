# MediMotion

T3 Gemstone O1 üzerinde yol kusuru tespiti ve açıkça etiketlenmiş sentetik IMU eşleştirme prototipi.

## Problem ve kullanım senaryosu

Acil sağlık hizmetlerinde hastanın sağlık kuruluşuna zamanında ulaştırılması kadar, yolculuk sırasında maruz kaldığı sarsıntının azaltılması da önemlidir. Çukur, kasis ve bozuk yol yüzeyleri hasta taşıma konforunu etkileyebilir. MediMotion, yol görüntülerinden elde edilen tespitleri yolculuk verileriyle birleştirerek ambulans ekiplerine güzergâh değerlendirmesinde yardımcı olmayı amaçlar.

Bu ihtiyacı destekleyen bir saha çalışmasında, 1.487 hastaneler arası ambulans yolculuğunda gürültü ve titreşim verileri toplanmıştır. Hasta taşınan yolculukların yaklaşık %68’inde ortalama titreşim, sağlıklı yetişkinler için konforlu kabul edilen aralığın üzerinde bulunmuştur. Aynı hastaneler arasındaki iki rotada yapılan 111 yolculuğun karşılaştırılması, yol türüne göre titreşim maruziyetinin değişebildiğini göstermiştir. Bu bulgular güzergâh değerlendirme ihtiyacını destekler. [Partridge ve diğerleri (2025), Using a novel smartphone app to track noise and vibration exposure during neonatal ambulance transport](https://pubmed.ncbi.nlm.nih.gov/39762002/); [açık erişim tam metin](https://pmc.ncbi.nlm.nih.gov/articles/PMC12229049/).

### 1. Ambulanslardan toplanan verilerle güzergâh değerlendirmesi

Bu senaryoda MediMotion, ambulansın ön kamerasından alınan yol görüntülerini araç üzerindeki T3 Gemstone O1 kartında işler. Tespit edilen çukur ve kasislerin konum ve zaman bilgileriyle kaydedilmesi; gerçek IMU ölçümleriyle yolculuk sırasında oluşan sarsıntının değerlendirilmesi hedeflenir.

Farklı ambulansların zaman içinde aynı yol kesimlerinden topladığı kayıtlar, yol ağına ilişkin ortak bir veri birikimi oluşturur. Böylece güzergâhlar yalnızca tahmini ulaşım süresine göre değil, yol yüzeyinin durumu ve önceki geçişlerde ölçülen sarsıntı düzeyine göre de karşılaştırılabilir.

Amaç, **yol kesimleri ve güzergâhlar için bir konfor puanı** üretmektir. Ambulans ekibi, alternatif rotaların tahmini sürelerini ve konfor puanlarını birlikte inceleyerek hasta durumu ve görevin aciliyetine uygun bir seçim yapabilir. Sistem, sağlık ekibinin kararını destekleyen ek bilgi sağlar.

Örneğin iki güzergâh arasında kısa bir süre farkı varsa, önceki ambulans geçişlerinde daha az sarsıntı kaydedilen yol tercih edilebilir. Tekrarlanan geçişlerden gelen yeni kayıtlarla yol durumunun güncellenmesi; eski, tek seferlik veya birbiriyle çelişen ölçümlerin ayrıca değerlendirilmesi hedeflenir.

![Ambulansın ön kamerasıyla yol analizi ve alternatif güzergâhların değerlendirilmesi](docs/gorseller/ambulans-rota-analizi.png)

### 2. Drone destekli ileri yol analizi

Bu senaryoda MediMotion’un, ambulansın ön kamerasına ek olarak drone üzerinde çalışan bir yol analiz bileşeniyle kullanılması hedeflenir. Ambulansın ilerleyeceği yol hakkında yeterli bilgi bulunmadığında veya zorlu bir yol kesimine girileceğinde, uygun uçuş koşulları ve izinler altında drone ile ön inceleme yapılması öngörülür.

Drone, ambulansın önündeki yol kesimini havadan görüntüler. Drone üzerindeki T3 Gemstone O1 kartında çalışan modelin çukur, kasis ve bozuk yüzey adaylarını tespit etmesi; sonuçların konum, zaman ve güven skoru bilgileriyle ambulansa aktarılması amaçlanır.

Ambulans ekibi bu bilgileri, henüz ulaşmadığı yol kesiminin durumunu değerlendirmek için kullanabilir. Yaklaşan bir bozuk zemin bölgesi için önceden uyarı verilmesi, uygun hızın belirlenmesine ve gerekirse alternatif yolun değerlendirilmesine yardımcı olabilir. Drone’dan gelen kayıtların daha sonra ortak güzergâh veri birikimine eklenmesi de hedeflenir.

Bu senaryo, ilk kullanımın tamamlayıcısıdır: **geçmiş ambulans kayıtları güzergâhın önceki durumunu, drone ise ilerideki belirli bir kesimin güncel görünümünü sağlar.**

![Ambulansın önünde ilerleyen drone ile yol taraması ve analiz verisinin ambulansa aktarılması](docs/gorseller/ambulans-drone-yol-analizi.png)

### Mevcut prototipin kapsamı

Mevcut prototipte, TI YOLOX-Nano-Lite tabanlı modelimi çukur, kasis ve araç görüntülerinden oluşan veri setleriyle ince ayar (fine-tuning) yaparak geliştirdim. Modeli T3 Gemstone O1 üzerinde çalıştırmak için ONNX biçimine aktarıp TIDL INT8 için derledim. Prototip, kayıtlı yol videosunda çukur ve kasis tespitini tamamen kart üzerinde çalıştırır; sonuçları web arayüzünde kutu ve renkli kaplamayla gösterir. Arayüzdeki IMU verisi ve konfor puanı sentetik demo senaryosuna aittir.

Gerçek ambulanslardan ortak veri toplama, konumlandırılmış yol kayıtları, gerçek IMU tabanlı konfor puanlaması, rota önerisi ve drone–ambulans veri paylaşımı henüz uygulanmış veya sahada doğrulanmış değildir. Bunlar projenin hedeflenen geliştirme senaryolarıdır.

## Donanım düzeneği

T3 Gemstone O1 Obsidian / TI AM67A, YOLOX ağı için TIDL INT8 kullanır. Bu teslimdeki demo girdisi karttaki kayıtlı yol videosudur; bilgisayar kartın çıktısını görüntüler. Arayüzdeki IMU eğrisi ve bu eğriyle kurulan eşleşmeler **sentetik senaryoya** aittir.

## Kurulum ve çalıştırma

Referans ortam Ubuntu 22.04 Minimal v2026.1 + EdgeAI 11.0'dır. Ölçümler Ubuntu 24.04 / Python 3.12 / EdgeAI 11.0 kartında yapıldı; Ubuntu 22.04 kurulumu henüz doğrulanmadı.

Repo kökünden resmî testi çalıştırın:

~~~bash
sudo python3 olcum/calistir.py --takim medimotion
~~~

Kayıtlı yol videosuyla demoyu başlatın:

~~~bash
sudo bash -c 'source /opt/t3-edgeai-env && cd takimlar/medimotion && python3 -u src/canli_yol.py --host 0.0.0.0 --port 8765 --video demo/yol-girdi-30fps.mp4'
~~~

Kart USB üzerinden bağlıyken [http://192.168.7.2:8765/](http://192.168.7.2:8765/) adresini açın (IP: `192.168.7.2`, port: `8765`). Varsayılan mod tam karedir. Arayüzde **İşlem FPS** ve **Kaynak FPS** ayrı gösterilir. Demo [30 FPS kayıtlı video](demo/README.md) ve sentetik IMU kullanır. Durdurmak için terminalde `Ctrl+C` tuşlarına basın.

## Model

- **Mimari/görev:** TI YOLOX-Nano-Lite, 416×416 BGR float32, ham 0–255 giriş; 0 çukur, 1 kasis, 2 araç.
- **Seçilen dosyalar:** [ONNX, checkpoint ve AM67A TIDL çıktıları](model/yolox/). ONNX/artifacts aynı paket olarak kullanılmalı; [SHA256 listesi](model/yolox/SHA256SUMS) korunmalı.
- **Çıkarım:** Geniş karelerde letterbox ve kareye ölçeklenmiş görünümler özgün koordinatlarda sınıf bazlı NMS ile birleştirilir. Kare görüntülerde bir çağrı vardır. Ağ TIDL'de; yeniden boyutlandırma, koordinat dönüşümü, NMS ve olay mantığı CPU'dadır. Her çağrıda gerçek TI alt grafik süreleri doğrulanır.
- **Eğitim:** İlk model 50 epoch, yeni ince ayar 12 epoch; yeni denemeler içinden geliştirme COCO AP'siyle 4. epoch seçildi. [Eğitim kaydı](model/yolox/training-record.json), [betikler ve ortam](training/README.md).
- **Veri:** RDD2022 D40, Speed Bump v3 ve COCO val2017 araç etiketleri. İlk notebook 4.984/996/666 görüntü oluşturuyordu. Yeniden ince ayar 4.991 eğitim ve 884 geliştirme görüntüsü kullandı. [Veri köken denetimi](docs/teslim-kanitlari/veri-koken-denetimi.json).
- **Metrik:** Ana metrik çukur ve kasis COCO AP50 değerlerinin eşit ortalamasıdır. Sınıf ve IoU≥0,50 kutu eşleşmesini ölçer. Değerlendirme skor tabanı 0,05; demo gösterim eşiği 0,30'dur. Araç AP50 ek tanıdır.
- **Derleme:** TI EdgeAI TIDL Tools 11_00_06_00, AM67A INT8; yalnız yeni eğitimden 40 görüntünün 62 görünümü ve 10 kalibrasyon turu. [Kalibrasyon kaydı](model/yolox/calibration-manifest.json). 251 ağ düğümü tek TIDL alt grafiğine derlendi.
- **Başlangıç/kaynaklar:** [TI YOLOX kodu](https://github.com/TexasInstruments/edgeai-yolox), [ilk ağırlık](https://software-dl.ti.com/jacinto7/esd/modelzoo/latest/models/vision/detection/coco/edgeai-yolox/yolox_nano_ti_lite_26p1_41p8_checkpoint.pth), [RDD2022](https://doi.org/10.6084/m9.figshare.21431547.v1), [Speed Bump v3](https://universe.roboflow.com/road-safety/speed-bump-tonyt/dataset/3), [COCO](https://cocodataset.org/#download).

## Sonuçlar

| Ölçüm | Son resmî test (`ede91a7`) |
|---|---:|
| Görüntü sayısı | 493 |
| Çukur/kasis mAP50 | 0,6323 |
| Çukur AP50 | 0,4017 |
| Kasis AP50 | 0,8629 |
| İşlem FPS | **46,31** |
| Ortalama işlem gecikmesi | 21,59 ms |
| p95 işlem gecikmesi | 39,96 ms |
| TIDL çağrısı | 597 |

[Optimizasyon ve doğrulama kayıtları](docs/fps-optimizasyonu.md).

![T3 Gemstone O1 üzerinde çalışan MediMotion web arayüzü](docs/gorseller/web-arayuzu.gif)

| Çukur örneği 1 | Çukur örneği 2 |
|---|---|
| ![Isı kaplamalı çukur tespiti 1](docs/gorseller/cukur-isi-01.jpg) | ![Isı kaplamalı çukur tespiti 2](docs/gorseller/cukur-isi-02.jpg) |

**Video demosundan çukur tespiti — 2,3. saniye**

![Videodan ısı kaplamalı çukur tespiti](docs/gorseller/videodan-cukur-isi.jpg)

[Görsel kaynakları ve üretim kaydı](docs/gorseller/README.md).

## Demo videosu

[Mevcut MediMotion tanıtım videosu](https://youtu.be/3Cb6dlD65SA)

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Teslimde üç sınıflı YOLOX ince ayarı, AM67A/TIDL INT8 dosyaları, en-boy oranına duyarlı ortak çıkarım, çözünürlüğe uyarlanan pencere yolu, kaynak etiketi görünür sentetik IMU demosu ve tekrarlanabilir ölçüm kayıtları bulunur. Bu incelemede yeni model eğitilmedi veya derlenmedi; mevcut iki sürüm karşılaştırıldı, belgeler ve teslim kopyası hazırlandı.

## Kullanılan yapay zekâ araçları

Codex, önceki veri hazırlama, IMU/kalibrasyon geliştirmesi, model aktarımı ve testlerde; bu teslim incelemesinde karşılaştırma, veri köken denetimi ve dokümantasyonda kullanıldı. Claude, ilk görüntü parçaları denemesinde kullanıldı. AI çıktıları doğrulanmış ölçümlerin yerine geçirilmedi.

## Takım ve lisans

- **Takım:** MediMotion; **takım kaptanı:** Emirsw. Üye/forum üyeliği, varsa lise danışmanı ve onay koşulları ekip tarafından teyit edilmelidir; bu incelemede doğrulanmadı.
- **Proje lisansı:** [MIT](LICENSE). Veri ve hazır model hakları bu lisansla otomatik değişmez.
- **Kod/kütüphaneler:** [TI edgeai-yolox Apache-2.0](https://github.com/TexasInstruments/edgeai-yolox), [ONNX Runtime MIT](https://github.com/microsoft/onnxruntime/blob/main/LICENSE), [OpenCV](https://opencv.org/license/), [NumPy](https://numpy.org/doc/stable/license.html), [pycocotools](https://github.com/ppwwyyxx/cocoapi/blob/master/license.txt).
- **Veri:** RDD2022 ve Speed Bump v3 CC BY 4.0; [COCO etiketleri/görüntü koşulları](https://cocodataset.org/#termsofuse), [493 setinin kaynak ve lisans denetimi](test-seti/README.md). COCO görsellerinde NC/ND koşulları bulunur; dosya bazlı atıf ve yeniden dağıtım denetimi tamamlanmadan yayın yapılmamalıdır.
- İlk TI checkpoint dosyasına özgü yeniden dağıtım lisansı, tüm görsel hakları ve demo kişisel veri kontrolleri bu incelemede kesinleştirilmedi; [teslim denetimindeki](docs/teslim-denetimi.md) açık maddeler yayımdan önce tamamlanmalıdır.
