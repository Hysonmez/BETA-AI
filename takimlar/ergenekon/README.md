# VİRA Edge: Uçta Araç Tipi Tespiti ve Sayımı

T3 Gemstone O1 üzerinde, kameradan gelen görüntüde araçları 7 tipe (hatchback, kamyon, minibüs, panelvan, pickup, sedan, SUV) ayırıp sayan; görüntüyü karttan dışarı çıkarmadan yalnızca sayım verisi üreten yol kenarı trafik analizi.

## Problem ve kullanım senaryosu

Yol ve kavşaklardaki araç kompozisyonu (ağır vasıta oranı, hafif ticari araç yoğunluğu, binek araç tipleri) yol bakım planlaması, gürültü/emisyon tahmini ve ulaşım planlaması için gereken temel veridir. Bugün bu veri ya elle sayımla ya da görüntünün merkezî bir sunucuya aktarılmasıyla toplanır.

Çözümün kart üzerinde (uçta) çalışmasının gerekçeleri:

- **Gizlilik (KVKK):** Ham görüntüde plaka ve yüz gibi kişisel veriler bulunur. VİRA Edge görüntüyü kartta işler ve dışarıya yalnızca `{"zaman", "kimlik", "tip"}` biçiminde sayım olayları verir (`--akis-yok` kipi). Görüntü hiçbir sunucuya gönderilmez.
- **Bant genişliği ve bağlantı:** Kırsal yollarda ve şantiye girişlerinde sürekli video aktarımı için gereken bağlantı çoğu zaman yoktur; sayım olayları birkaç bayttır.
- **Gecikme ve maliyet:** Bulut çıkarımı yoktur; kart, kamera ile birlikte tek başına çalışan düşük güçlü bir sayım istasyonudur.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A; çıkarım C7x/MMA derin öğrenme hızlandırıcısında).
- **Kart erişimi:** Takımın kendi kartı yoktur. Uzaktan erişim talebimize (20 Aralık 2026) teslim saatinden önce yanıt alınamadı. Bu yüzden geliştirme ve doğruluk ölçümü bilgisayarda, TI'ın TIDL PC emülasyonuyla yapıldı; demo videosu da bilgisayarda kaydedildi (bkz. "Demo videosu").
- **Kamera:** Uygulama karta bağlı USB/MIPI CSI kamerayı (`--kaynak 0`), ağ üzerinden gelen bir görüntü akışını ya da video dosyasını kaynak olarak kullanır. Uzaktan erişim kartlarına takıma özel çevre birimi bağlanamadığı için uzaktan çalışmada telefon kamerasının görüntüsü MJPEG olarak SSH tüneliyle karta aktarılır (T3 forumunda veri kaynağı olarak kabul edildiği belirtilmiştir).
- **Bağlantı şeması (uzaktan erişimle çalışma için planlanan):**

```
telefon kamerası (MJPEG, yerel ağ) ──> dizüstü bilgisayar ──ssh -R 9000:<telefon>:8080──> O1 (127.0.0.1:9000)
O1: src/canli.py ── TIDL (C7x/MMA) ──> sayım olayları (olaylar.jsonl) + izleme akışı (:8080) ──ssh -L 8080──> tarayıcı
```

![Düzenek: bağlantı şeması](docs/duzenek.png)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (repo kök dizininden)
sudo apt update && sudo apt install t3-gem-o1-edgeai git      # referans ortam (şartname md. 4)
pip3 install -r takimlar/ergenekon/requirements.txt
bash takimlar/ergenekon/kurulum.sh                              # ONNX parçalarını birleştirir, SHA256 doğrular

# Uygulamayı çalıştırma (TIDL hızlandırıcısı root ister)
sudo su
source /opt/t3-edgeai-env
cd takimlar/ergenekon
python3 src/canli.py --kaynak 0                                 # USB kamera; tarayıcıda http://<kart>:8080
python3 src/canli.py --kaynak http://127.0.0.1:9000/video       # SSH tüneliyle gelen telefon kamerası
python3 src/canli.py --kaynak 0 --akis-yok                      # görüntü yayınlamadan yalnızca sayım
python3 src/canli.py --kaynak trafik.mp4 --akis-yok --kayit demo.mp4   # işlenmiş görüntüyü dosyaya yaz

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim ergenekon
```

## Model

- **Mimari:** YOLO26m tabanlı nesne tespiti (Ultralytics; 20,0 M parametre, 67,7 GFLOPs), DFL'li (reg_max=16) tespit başlığı, giriş boyutu 640×640
- **Model biçimi:** ONNX (opset 17) + TIDL 11.0 için derlenmiş dosyalar (`model/artifacts/`)
- **Model dosyaları:** `model/parcalar/` (ONNX, 50 MB'tan küçük parçalar; `kurulum.sh` birleştirir) ve `model/artifacts/` (TIDL)
- **Görev türü:** Nesne tespiti (araç kutusu + 7 araç tipi)
- **Başarım metriği ve gerekçesi:** mAP@0.5. Görev hem aracı bulmayı (konum) hem tipini doğru söylemeyi (sınıf) gerektirir; mAP@0.5 ikisini birlikte ölçer ve güven eşiğinden bağımsızdır, bu yüzden sayım uygulamasında kullanılacak eşik seçilmeden önce modelin kendisini karşılaştırmaya uygundur. Sayım için asıl önemli olan sınıf doğruluğu olduğundan, kutunun sıkılığını cezalandıran mAP@0.5:0.95 yalnızca ek metrik olarak raporlanır. Sınıf bazında AP50, kesinlik ve duyarlılık da `sonuc.json`'da verilir. Hesap, Ultralytics'in doğrulama yöntemiyle birebir aynıdır (güven 0,001, NMS IoU 0,7, 101 noktalı AP; `src/metrik.py`).
- **Eğitim verisi:** VehicleTrainTestVal_v3: takımın Roboflow'da derlediği, 7 sınıflı, YOLO biçiminde etiketli 24.265 görüntü (eğitim 19.226, doğrulama 2.682, test 2.357; toplam 36.233 araç kutusu, 988 arka plan görüntüsü). Bu veri repoya eklenmemiştir.
  - **Temel kaynak:** Açık kaynaklı [AIDOVECL](https://huggingface.co/datasets/amir-kazemi/aidovecl-vehicle-detection-classification-localization) veri seti: gerçek araç görüntüleri ve bunların yapay zekâyla genişletilmiş (outpainting) sahneleri.
  - **Eklenen kaynaklar:** Yerli araçların temsili için Roboflow Universe'ten [Togg-Car](https://universe.roboflow.com/cemres-workspace-2ogpv/togg-car) ve yapay zekâyla üretilmiş TOGG görüntüleri; hatchback sınıfındaki dengesizlik için [Vehicle Body Style Dataset](https://universe.roboflow.com/research-projects-qodgb/vehicle-body-style-dataset).
  - **Lisans:** Üç kaynağın lisansı da CC BY 4.0'dır.
  - **Sınıf eşleme:** Kaynak kümelerin sınıfları 7 hedef sınıfa eşlendi (truck → kamyon, kargo/ticari van → panelvan); coupe, otobüs ve minivan gibi hedef dışı sınıflar çıkarıldı.
- **Test verisi:** `test-seti/`: Google Open Images V7'nin doğrulama ve test bölümlerinden seçilmiş **260 görüntü** (görüntüler CC BY 2.0, etiketler CC BY 4.0; atıflar `test-seti/kaynaklar.csv`'de).
  - **Neden ayrı bir kaynak:** Eğitim veri setinin kendi test bölümü kullanılmadı. O bölümün %22'si eğitim ve doğrulama görüntülerinin yakın kopyasıydı (`training/sizinti_tara.py`).
  - **Etiketler:** Kutular ve araç tipleri Open Images'ın insanlarca çizilmiş kutularından ve insanlarca doğrulanmış etiketlerinden kurallı olarak türetildi (`training/oi_sec.py`). Görüntüler tek tek gözden geçirildi; kararlar `training/oi_inceleme.csv`'de.
  - **Eğitimle çakışma:** Eğitim verisine görsel olarak benzeyen 23 görüntü çıkarıldı.
  - **Kişisel veri:** Plakalar ve yüzler bulanıklaştırıldı (`training/plaka_yuz_bul.py`) ve tüm görüntüler gözle denetlendi.
  - Ayrıntılar: [test-seti/README.md](test-seti/README.md).
- **Eğitim süreci:** Model, takımın TEKNOFEST 2026 5G & Yapay Zekâ ile Akıllı Yol Güvenliği Yarışması için geliştirdiği VİRA Vision projesinde Ultralytics ile eğitildi: 150 epoch, batch 128, 640 piksel, SGD, EVREN platformunda 8× NVIDIA H200 (34 dk). Doğrulama setinde kesinlik %83,7, duyarlılık %82,8, mAP@0.5 %87,9, mAP@0.5:0.95 %72,4. Bu değerler veri setinin özgün bölümlemesiyle ölçülmüştür ve iyimserdir: o bölümlemede doğrulama ve test görüntülerinin bir kısmı eğitim görüntülerinin yakın kopyasıdır. Bağımsız test setindeki sonuçlar aşağıdadır. Bu yarışmada yeniden eğitim yapılmadı; model O1 için dönüştürüldü ve nicemlendi.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00 (`c7x_firmware_version=11_00_00_00`, kartın C7x yazılımıyla uyumlu; derlenmiş ağ başlığı `0x20250429`):
  1. `training/onnx_disa_aktar.py`: `.pt` → ONNX (statik 1×3×640×640, opset 17)
  2. `training/onnx_kes.py`: grafik son işlemeden (DFL, kutu çözme, sigmoid) önce kesilir; her ölçeğin kutu ve sınıf çıktıları ayrı tutulur (INT8'de ayrı ölçek). TIDL uyumu için iki birebir eşdeğer dönüşüm: SPPF'teki 5×5 MaxPool → ardışık iki 3×3 MaxPool (TIDL 5×5/1 havuzlamayı desteklemiyor); onnxslim'in boşta bıraktığı Split çıktıları ve C2PSA dikkat bloğundaki q/k/v ayrımı → Slice (TIDL'ın ağ iyileştirme adımı boşta çıktılı Split'te hata veriyor). Dönüşüm sonrası tahminler `.pt` ile birebir aynıdır (kutu farkı 0,00 piksel).
  3. `training/kalibrasyon_sec.py`: eğitim bölümünden sınıflara dengeli dağılmış 20 kalibrasyon görüntüsü seçilir (test setinden görüntü kullanılmaz).
  4. `training/tidl_derle.py`: eğitim sonrası nicemleme (PTQ). 8 bit (`tensor_bits=8`), asimetrik kanal bazlı ölçek (`quantization_scale_type=4`), gelişmiş sapma kalibrasyonu (`accuracy_level=1`), 20 kare × 3 kalibrasyon iterasyonu. Ağın 6 çıkışı (her ölçeğin kutu ve sınıf çıktısı) 16 bit tutulur (`output_feature_16bit_names_list`): bu çıktılar CPU'da DFL ile kutu konumuna çevrildiği için 8 bitlik yuvarlama hatası kutuları kaydırabilir. Kalibrasyon kaynağı, `accuracy_level` ve 16 bit tutulan katmanlar değiştirilerek 9 ayar derlendi; karşılaştırma "Sonuçlar" bölümünde.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Ağın 386 düğümünün tamamı tek alt grafik olarak C7x/MMA'da çalışır (dikkat bloğundaki MatMul/Softmax dahil); CPU'ya düşen katman yoktur. CPU'da (Arm Cortex-A53) yalnızca ön işleme (letterbox ölçekleme, normalizasyon) ve son işleme (DFL, kutu çözme, sigmoid, NMS; numpy) çalışır.
- **Hazır model kullanıldıysa:** Ultralytics YOLO26m mimarisi ve COCO ön eğitimli başlangıç ağırlıkları (AGPL-3.0) üzerine takımın kendi verisiyle eğitilmiştir.

## Sonuçlar

### Kartta: `olcum/calistir.py` ile `test-seti/` üzerinde (`sonuc.json`)

Uzaktan kart erişimi talebimize teslim saatinden önce yanıt alınamadığı için kart üzerinde ölçüm yapılamadı. Bu yüzden FPS ve gecikme değerleri verilemiyor.

- **Ölçüm hazırlığı:** `degerlendir.sh`, jürinin kartta çalıştıracağı `olcum/calistir.py` için hazırdır. `sonuc.json`'a mAP@0.5'i (başarım metriği), uçtan uca FPS'i (ön işleme, çıkarım ve son işleme), ortalama ve p95 gecikmeyi ve yalnız çıkarım süresini yazar.
- **Beklenen doğruluk:** Kartta ölçülecek mAP'in, aşağıdaki TIDL PC emülasyonu sonucuyla (mAP@0.5 %70,4) aynı ya da çok yakın olması beklenir. Emülasyon, hızlandırıcının tamsayı hesabını bilgisayarda taklit eder.
- **Hızlandırıcı ve CPU karşılaştırması:** Bu karşılaştırma, kart erişimi sağlandığında aynı test setiyle yapılacaktır (`python3 src/degerlendir.py --cpu --sonuc cpu.json`). Nicemlemenin doğruluğa etkisi aşağıda bilgisayarda ölçülmüştür.

### Nicemlemenin doğruluğa etkisi (bilgisayarda, `test-seti/`, 260 görüntü)

Kayan noktalı model ONNX Runtime ile CPU'da, INT8 modeller TI'ın TIDL PC emülasyonuyla çalıştırıldı (`training/emulasyon_degerlendir.py`). Emülasyon, hızlandırıcının tamsayı hesabını bilgisayarda taklit eder.

| Model | mAP@0.5 (%) | mAP@0.5:0.95 (%) | Kesinlik (%) | Duyarlılık (%) |
|---|---|---|---|---|
| Float32 (nicemlenmemiş referans) | 73,8 | 65,9 | 71,0 | 69,8 |
| **INT8, çıkışlar 16 bit (seçilen; `model/`)** | **70,4** | **59,3** | **68,4** | **67,7** |
| INT8, çıkışlar ve ilk katman 16 bit | 62,9 | 55,5 | 58,4 | 63,4 |

| Sınıf | AP50 Float32 (%) | AP50 INT8, seçilen (%) |
|---|---|---|
| hatchback | 75,5 | 63,1 |
| kamyon | 85,5 | 81,8 |
| minibüs | 55,6 | 65,5 |
| panelvan | 46,5 | 43,2 |
| pickup | 94,8 | 86,8 |
| sedan | 74,9 | 70,9 |
| SUV | 83,7 | 81,2 |

- **Nicemleme kaybı:** mAP@0.5'te 3,4, mAP@0.5:0.95'te 6,6 puan. Kaybın sıkı IoU eşiklerinde daha büyük olması, önemli bir kısmının kutu konumundan geldiğini gösteriyor.
- **İlk katmanın 16 bit tutulması:** COCO görüntüleriyle kalibre edilen ön denemede, 7 görüntüde kutu uyumunu artırmıştı (float modele göre ortalama IoU 0,88 → 0,95). 260 görüntülük test setinde ise mAP@0.5'i 7,5 puan düşürdü ve seçilmedi: küçük ön denemedeki iyileşme genele yayılmadı.
- **Zayıf sınıflar:** Minibüs ve panelvan, nicemlemeden bağımsız olarak en zayıf sınıflar. Eğitim verisinde benzer gövdeli araçlar (ör. Toyota Hiace) iki sınıfta da etiketlenmiş; etiket tutarlılığı, modelin iyileştirilmesinde ilk ele alınacak konudur.

## Demo videosu

**[VİRA Edge demo videosu (YouTube)](https://youtu.be/KQ0g27DzISk)**

- **Ne gösteriyor:** `src/canli.py`, takımın 20 Aralık 2026 akşamı yol kenarında park halindeki araçları elde tutulan telefonla çektiği 49 saniyelik videoyu gerçek zaman hızında işliyor: araçları bulup takip ediyor, 7 tipe ayırıyor ve tiplerine göre sayıyor. Bu görüntüler eğitim ve test setlerinde yoktur. Kayıt, uygulamanın kendi çıktısıdır (`--kayit`); kesintisiz ve kurgusuzdur.
- **Neden bilgisayarda:** Uzaktan kart erişimi talebimize teslim saatinden önce yanıt alınamadığı için demo, aynı kodun bilgisayarda (CPU, float32 model) çalıştırılmasıyla kaydedildi; ekranın sol üstünde "PC | CPU" yazar. Kartta aynı uygulama INT8 modeli TIDL ile C7x/MMA hızlandırıcısında çalıştırır ve ekranda "T3-GEM-O1 | TIDL (C7x/MMA)" yazar.
- **Gizlilik:** Girdi videosundaki plakalar ve yüzler bulanıklaştırıldı (`training/video_anonim.py`). Uygulama ayrıca araç kutularının alt bölgesini bulanıklaştırdı (`--plaka-bulanik`).
- **Komut:** `python3 src/canli.py --kaynak demo_girdi.mp4 --cpu --akis-yok --plaka-bulanik --kayit demo.mp4 --kayit-fps 5`

## Bu yarışmadaki katkı

Proje, takımın TEKNOFEST 2026 5G & Yapay Zekâ ile Akıllı Yol Güvenliği Yarışması için geliştirdiği [VİRA Vision](https://github.com/batuhanturkyilmaz/vira-vision)'dan (MIT; NVIDIA GPU'da Ultralytics/PyTorch ile çalışan araç ve sürücü analizi hattı) türetilmiştir. VİRA Vision'ın araç tipi modeli (`vehicleType.pt`) bu yarışmada T3 Gemstone O1'e taşındı:

- Model, PyTorch/Ultralytics bağımlılığı olmadan kartta çalışacak şekilde ONNX'e aktarıldı; DFL, kutu çözme ve NMS numpy ile yeniden yazıldı ve Ultralytics'le birebir aynı sonuç verdiği doğrulandı.
- TIDL derleyicisinin hata verdiği iki yapı (5×5 MaxPool, boşta çıktılı Split) eşdeğer dönüşümlerle giderildi; ağın tamamı tek parça halinde hızlandırıcıda çalışır hale getirildi.
- Eğitim sonrası INT8 nicemleme (TIDL PTQ) için 9 ayar derlendi; en iyi iki aday eğitim verisiyle yeniden kalibre edilip bağımsız test setinin tamamında karşılaştırılarak seçildi.
- Eğitim veri setinin özgün bölümlemesindeki sızıntı (test bölümünün %22'si eğitim görüntülerinin yakın kopyası) tespit edildi; bunun yerine eğitim verisinden bağımsız, lisansı açık bir test seti (Open Images V7, 260 görüntü) hazırlandı, plaka ve yüzler bulanıklaştırıldı.
- Ultralytics doğrulamasıyla aynı sonucu veren numpy mAP hesabı (`src/metrik.py`), değerlendirme betiği ve test seti hazırlama araçları yazıldı.
- Kartta çalışacak şekilde tasarlanan; canlı araç takibi ve tip sayımı yapan, görüntüyü dışarı çıkarmadan yalnızca sayım olayı üretebilen uygulama (`src/canli.py`) geliştirildi ve bilgisayarda denendi.
  - **Yarım görünen araçlar:** Kadrajın sol ya da sağ kenarında yarım kalan araçlar tip oylamasına ve sayıma katılmaz; araç tam göründüğü karelerde sayılır. Takımın çektiği 49 saniyelik gece videosunda (park halindeki araçlar, elde tutulan telefon) bu kural toplam sayımı 21'den 13'e, yanlış "kamyon" sayımını 10'dan 6'ya indirdi.
  - **Güven eşiği:** INT8 modelin skorları aynı videonun karelerinde float modele göre yaklaşık %30 düşük çıktı (ortanca oran 0,69). Bu yüzden kartta varsayılan güven eşiği 0,25, CPU'da 0,35'tir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): yarışma araştırması; ONNX/TIDL dönüştürme ve derleme betikleri, derleme hatalarının ayıklanması ve nicemleme denemeleri; değerlendirme, test seti hazırlama (seçim, sızıntı taraması, anonimleştirme) ve canlı uygulama kodu; dokümantasyon.

## Takım ve lisans

- **Takım:** ERGENEKON
- **Takım Kaptanı:** [batuhanturkyilmaz](https://github.com/batuhanturkyilmaz)
- **Üyeler:** [batuhanturkyilmaz](https://github.com/batuhanturkyilmaz), [AbdullahZeynel](https://github.com/AbdullahZeynel), [asandikci](https://github.com/asandikci)
- **T3 Gemstone Forum profilleri:** [batuhanturkyilmaz](https://community.t3gemstone.org/u/batuhanturkyilmaz), [Abdullah_Zainel](https://community.t3gemstone.org/u/Abdullah_Zainel), [asandikci](https://community.t3gemstone.org/u/asandikci)
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın. Model ağırlıkları Ultralytics ile eğitildiği için AGPL-3.0 koşullarına da tabidir.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Ultralytics YOLO26 (mimari, eğitim ve ONNX dışa aktarma; yalnızca bilgisayarda) — AGPL-3.0
  - TI edgeai-tidl-tools 11_00_06_00 (derleme; yalnızca bilgisayarda) — BSD-3-Clause / TI lisansı
  - ONNX Runtime + TIDL Execution Provider (kartta, referans ortamda hazır) — MIT / TI lisansı
  - OpenCV (`opencv-python-headless`) — Apache-2.0; NumPy — BSD-3-Clause
  - Eğitim verisinin kaynakları (veri repoda yoktur): AIDOVECL (HuggingFace), Togg-Car ve Vehicle Body Style Dataset (Roboflow Universe) — üçü de CC BY 4.0
  - Test seti: Google Open Images V7 görüntüleri — CC BY 2.0 (görüntü başına atıf: `test-seti/kaynaklar.csv`); Open Images etiketleri — CC BY 4.0, Google LLC
  - Test setinin anonimleştirilmesinde (yalnızca bilgisayarda, repoda yok): morsetechlab/yolov11-license-plate-detection plaka sezicisi — AGPL-3.0; OpenCV Zoo YuNet yüz sezicisi — MIT
