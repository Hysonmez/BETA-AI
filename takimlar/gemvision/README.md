# GemVision: Drone İniş Bölgesi Segmentasyonu

Aşağı bakan bir kameradan gelen görüntüyü T3-GEM-O1 üzerinde, C7x/MMA hızlandırıcısında gerçek zamanlı olarak altı sınıfa ayıran ve bu segmentasyon haritasından en güvenli iniş noktasını seçen uçta çalışan (edge) bir sistem.

## Problem ve kullanım senaryosu

Acil durum ya da otonom iniş sırasında bir insansız hava aracının (İHA) altındaki alanın inişe uygun olup olmadığını kendi başına değerlendirebilmesi gerekir. Bu çalışmada problem iki aşamada ele alınmıştır:

1. **Semantik segmentasyon:** Her piksel aşağıdaki altı sınıftan birine atanır.
2. **İniş noktası seçimi:** Segmentasyon haritasından, tehlikeli bölgelere en uzak ve yeterince geniş güvenli alanın merkezi seçilir (bkz. "İniş noktası seçimi" bölümü).

| Kod | Sınıf | İniş için |
| --- | --- | --- |
| 0 | Düz zemin (asfalt, toprak, çakıl vb.) | Uygun |
| 1 | Çim | Uygun |
| 2 | Bitki örtüsü (ağaç, çalı) | Uygun değil |
| 3 | Su | Uygun değil |
| 4 | Yapı / engel (bina, duvar, direk, çit vb.) | Uygun değil |
| 5 | Canlı ve araç (insan, hayvan, araba, bisiklet) | Kesinlikle uygun değil |

**Uçta çalışmanın gerekçesi:** İniş kararı uçuş sırasında, milisaniyeler mertebesinde verilmelidir. Havada internet bağlantısı güvenilir değildir; görüntünün buluta gönderilip yanıt beklenmesi hem gecikmeye hem de bağlantı kopması durumunda karar verilememesine yol açar. Ayrıca yerdeki kişilerin görüntüsü cihaz dışına çıkmadığından gizlilik korunur. T3-GEM-O1'in C7x/MMA hızlandırıcısı, modeli düşük güç tüketimiyle gerçek zamanlı çalıştırmaya yeterlidir.

## Donanım düzeneği

- **Kart:** T3-GEM-O1 (TI AM67A)
- **Kamera:** Logitech C270, USB (V4L2, MJPG)
- **Görüntüleme:** Kartın ürettiği çizimli görüntü, aynı ağdaki bir bilgisayarın tarayıcısına MJPEG akışı olarak verilir (`canli.py --web`); kartta ekran gerekmez.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Derlenmiş model (`model/`) repoda bulunduğundan ayrıca indirme gerekmez ve kurulumdan sonra uygulama internet bağlantısı olmadan çalışır. Ek Python paketi gerekmez: `requirements.txt` boştur; `apt.txt`'deki `python3-opencv` ile `numpy` ve TIDL destekli `onnxruntime` referans ortamda hazır gelir.

```bash
# Kurulum (şablon gereği; ek paket kurulmaz)
pip install -r requirements.txt

# Kartta, takım klasöründen, root olarak (TIDL ortamı /opt/t3-edgeai-env ile yüklenir)
sudo su
source /opt/t3-edgeai-env

# Canlı uygulama: kamera -> segmentasyon -> iniş noktası -> çizim
# (kamera aygıtı `v4l2-ctl --list-devices` ile bulunur; /dev/video2 örnektir)
python3 src/canli.py --kaynak /dev/video2              # canli_cikti/canli.mp4 ve ozet.json kaydeder
python3 src/canli.py --kaynak /dev/video2 --goster     # karta ekran bağlıysa pencerede gösterir
python3 src/canli.py --kaynak /dev/video2 --web 8080   # aynı ağdaki bilgisayarda http://<kart-ip>:8080
python3 src/canli.py --kaynak ornek.mp4                # kamerasız çalışma: video dosyası ya da görüntü klasörü
# Durdurmak için q ya da Ctrl+C (çalışan çıkarım tamamlanıp uygulama düzgün kapanır).

# Görüntü klasörü üzerinde çıkarım ve süre ölçümü; --cpu ile hızlandırıcısız karşılaştırma
python3 src/kartta_dene.py --paket model --goruntuler <jpg klasörü> --cikti cikti/ [--cpu]

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim gemvision
```

### Tek komutla kurulum ve demo (`kur_ve_calistir.sh`)

Kart açıldıktan sonra canlı demoyu başlatmak için gereken adımları tek betikte toplar:

```bash
cd takimlar/gemvision
sudo bash kur_ve_calistir.sh
```

Betik sırasıyla şunları yapar ve her adımın sonucunu yazdırır:

1. Root yetkisini alır ve Edge AI ortamını (`/opt/t3-edgeai-env`) yükler.
2. Hızlandırıcının (C7x) hazır olduğunu denetler. Edge AI paketi ya da firmware kurulduktan sonra kart yeniden başlatılmadıysa durur ve yeniden başlatmayı önerir (aksi hâlde model açılırken `Unable to create TX channels for CPU [c7x_1]` hatası alınır).
3. İnternet ve DNS erişimini denetler. Ad çözümlemesi çalışmıyorsa mevcut `/etc/resolv.conf` dosyasını yedekleyip 8.8.8.8 sunucusunu ekler. İnternet yoksa güncelleme adımını atlar; demo internetsiz çalışır.
4. `git pull --ff-only` ile kodu günceller; başarısız olursa karttaki sürümle devam eder.
5. USB kamera sürücüsü (`uvcvideo`) yüklü değilse `kernel-module-uvcvideo-<çekirdek>` paketini kurar ve yükler.
6. Kamera aygıtını sürücüsüne bakarak bulur (`/dev/video0` ve `video1` kartın video kodlayıcısına aittir).
7. Canlı uygulamayı `--web` ile başlatır ve tarayıcıda açılacak adresi yazdırır.

Not: 3. ve 5. adımlar sistem ayarlarına dokunur (DNS yapılandırması, çekirdek modülü); bu adımlar yalnızca demo betiğinde vardır, `olcum/calistir.py` ile yapılan resmi değerlendirmede kullanılmaz.

```bash
sudo bash kur_ve_calistir.sh --olcum              # resmi ölçüm: olcum/calistir.py --takim gemvision
sudo bash kur_ve_calistir.sh --kontrol            # yalnızca denetimler, demo başlatılmaz
sudo bash kur_ve_calistir.sh --kaynak /dev/video4 # kamerayı ya da video dosyasını elle seçer
sudo bash kur_ve_calistir.sh --port 8081          # farklı port
sudo bash kur_ve_calistir.sh --guncelleme-yok     # git pull yapılmaz
```

## Canlı uygulama (`src/canli.py`)

Kameradan (USB / V4L2 ya da `--gst` ile GStreamer boru hattı) gelen her kare için:

1. Kare `cv2.resize` (INTER_LINEAR) ile 512×512'ye ölçeklenir ve RGB'ye çevrilir (`model/param.yaml` ile aynı ön işleme).
2. C7x/MMA hızlandırıcısında TIDL ile segmente edilir.
3. 128×128 sınıf haritası görüntünün en-boy oranına büyütülür ve `src/inis_noktasi.py` ile iniş noktası seçilir; kararlılık için önceki karenin noktası, hâlâ yeterince iyiyse korunur.
4. Renkli maske, iniş dairesi, FPS ve gecikme görüntünün üzerine çizilir; sonuç ekrana, tarayıcıya ya da `canli_cikti/canli.mp4` dosyasına verilir.

Okuma, çıkarım, iniş noktası seçimi ve çizim/kayıt ayrı iş parçacıklarında yürütülür; böylece model C7x'te çalışırken CPU sonraki kareyi hazırlar ve uçtan uca hız model süresine yaklaşır. Canlı kaynakta yalnızca en son kare işlenir, dolayısıyla gecikme birikmez. Çıkışta `canli_cikti/ozet.json` dosyası uçtan uca FPS'i (kare yakalamadan çizimin bitmesine kadar) ve her aşamanın süresini (ortalama, medyan, p95) içerir.

Kartta, 1280×768 boyutlu bir video kaynağıyla (`/opt/edgeai-test-data/videos/left-1280x768.h264`, görüntüleme boyutu 640×384) uçtan uca **26,6 FPS** ölçülmüştür. Kare başına ortalama süreler: okuma 21 ms, ön işleme 16 ms, model 29 ms, iniş noktası 18 ms, çizim 31 ms; kare yakalamadan çizime ortalama gecikme 96 ms. Aşamalar eşzamanlı çalıştığı için FPS'i en yavaş aşama belirler.

## Model

- **Mimari:** DeepLabV3+ (MobileNetV2 omurga, TI "edgeailite" sürümü: `deeplabv3plus_mobilenetv2_tv_edgeailite`), giriş boyutu 512×512.
- **Model biçimi:** ONNX + TIDL ile derlenmiş artifacts (8-bit).
- **Model dosyaları:** `model/model/model_best.onnx`, `model/artifacts/` (TIDL), `model/param.yaml`. Modelin son büyütme (Resize) katmanı çıkarılmıştır: model 128×128 sınıf haritası verir ve betikler bu haritayı en yakın komşu yöntemiyle görüntü boyutuna büyütür (`training/son_resize_cikar.py`; gerekçesi "Sonuçlar" bölümündedir).
- **Görev türü:** Semantik segmentasyon (6 sınıf).
- **Başarım metriği ve gerekçesi:** mIoU (sınıflar üzerinden ortalama kesişim/birleşim oranı). İniş güvenliği açısından az görülen ancak kritik sınıfların (su, canlı/araç) doğru bulunması gerekir. Piksel doğruluğu büyük alan kaplayan sınıflara (zemin, çim) ağırlık verdiği için yanıltıcıdır; mIoU ise her sınıfa eşit ağırlık verir. Uygulamaya özgü ek metrikler olarak güvensiz pikselin güvenli sınıflandırılma oranı ve seçilen iniş dairesinin gerçekte tamamen güvenli olma oranı da raporlanır. 8-bit nicemlemenin (quantization) etkisi, aynı modelin float (PC) ve kart/TIDL sonuçları karşılaştırılarak ölçülmüştür.
- **Eğitim verisi:** TU Graz Semantic Drone Dataset: nadir (tepeden) açıyla çekilmiş 400 yüksek çözünürlüklü drone görüntüsü, piksel düzeyinde 24 sınıf etiketli (sınıf numaralı PNG maskeler). 24 sınıf yukarıdaki 6 sınıfa eşlenmiş ve veri ModelMaker'ın beklediği COCO biçimine dönüştürülmüştür (`training/donustur_tugraz.py`, `training/class_mapping.json`). Veri 318 eğitim ve 82 doğrulama görüntüsüne ayrılmıştır (`training/bolme_*.txt`). Veri seti lisansı yeniden dağıtıma izin vermediğinden repoda bulunmaz (bkz. "Takım ve lisans" bölümü).
- **Test verisi:** `test-seti/` içindeki 30 görüntü ve piksel düzeyinde etiketlenmiş 30 maske ([Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)). Görüntülerin hiçbiri TU Graz veri setinden değildir ve eğitimde kullanılmamıştır: 26'sı Aralık 2026'da bina pencere ve balkonlarından çekilmiş fotoğraflar (gündüz, gece, kar, hareket bulanıklığı), 4'ü bir takım arkadaşının izniyle kullanılan drone videolarından alınmış karelerdir. Etiketleme modelin ön tahmininden başlatılmış ve her kare piksel düzeyinde elle düzeltilmiştir; emin olunamayan bölgeler 255 (yok say) bırakılmıştır. Ayrıntılar `test-seti/README.md` dosyasındadır.
- **Eğitim süreci:** T3/TI edgeai-tensorlab ModelMaker ile, Windows + WSL2 Ubuntu 22.04 üzerinde NVIDIA RTX 4070 GPU'da eğitilmiştir. ImageNet ön eğitimli MobileNetV2 omurgasından başlanarak 150 epoch ince ayar yapılmıştır: batch size 8, öğrenme oranı 0,001 (cosine planı, 1 epoch ısınma), weight decay 0,0001. Eğitim ve ModelMaker derlemesi yaklaşık 50 dakika sürmüştür. Ayar dosyası `training/config_segmentation_drone.yaml`, ModelMaker'a yapılan eklemeler `training/edgeai_tensorlab.patch` dosyasındadır. Yeniden üretme adımları `training/README.md` dosyasındadır.
- **Hızlandırıcıya derleme:** Kartın SDK'sı 11_00_00 olduğundan TIDL araçlarının **11_00_06_00** sürümü kullanılmıştır (11_00_08 ile derlenen artifacts kartta yüklenmemektedir). Son Resize katmanı `training/son_resize_cikar.py` ile çıkarıldıktan sonra model `training/derle_kart11.py` ile 8-bit olarak yeniden derlenmiştir. Grafik değiştiği için ModelMaker'ın nicemleme parametreleri kullanılmamış, kalibrasyon eğitim kümesinden yeniden yapılmıştır (`NOPROTO=1`). `model/param.yaml` ModelMaker derlemesinden alınmıştır ve ön işleme ayarlarını (cv2, INTER_LINEAR, 512×512, RGB) belgeler; içindeki araç sürümü (11.1), alt grafik sayısı (16) ve çıkış boyutu (512×512) o derlemeye aittir. Kartta çalışan `model/artifacts/` 11_00_06_00 ile tek alt grafik olarak derlenmiştir; kod `param.yaml` dosyasını okumaz.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Modelin tüm katmanları (123/123 düğüm, tek TIDL alt grafiği; `model/artifacts/allowedNode.txt`) C7x/MMA hızlandırıcısında çalışır. CPU'da yalnızca görüntü okuma, 512×512'ye ölçekleme, 128×128 haritanın görüntü boyutuna büyütülmesi, iniş noktası seçimi ve çizim yapılır.
- **Hazır model kullanıldıysa:** TI edgeai-tensorlab model zoo'daki `deeplabv3plus_mobilenetv2_tv_edgeailite` mimarisi kullanılmış, ImageNet ön eğitimli omurgadan başlanarak yukarıdaki veriyle eğitilmiştir (lisanslar aşağıdadır).

## İniş noktası seçimi

Segmentasyon haritasından en güvenli iniş noktasını `src/inis_noktasi.py` seçer (yalnızca numpy ve OpenCV; kartta CPU'da çalışır):

1. Düz zemin (0) ve çim (1) güvenli; diğer tüm sınıflar (bitki örtüsü, su, yapı, canlı/araç, bilinmeyen) tehlikeli kabul edilir. Görüntünün ötesi bilinmediği için görüntü kenarı da tehlike sayılır.
2. Her piksel için en yakın tehlikeye uzaklık OpenCV `distanceTransform` ile hesaplanır. Daha riskli sınıflar için kısa kenara oranla ek güvenlik payı uygulanır: canlı/araç %8, yapı/engel %3, su %2.
3. Bu güvenli uzaklığın en büyük olduğu nokta seçilir; görüntü merkezine yakın noktalar hafifçe tercih edilir. En büyük uzaklık, en küçük güvenli yarıçaptan (varsayılan olarak kısa kenarın %6'sı; irtifa biliniyorsa `metreden_piksele()` ile hesaplanır) küçükse güvenli nokta bulunmadığı bildirilir.
4. Video akışında noktanın kareden kareye sıçramaması için önceki karenin noktası, hâlâ yeterince iyiyse korunur.

```python
from inis_noktasi import inis_noktasi_sec, ciz
sonuc = inis_noktasi_sec(maske, onceki=onceki_sonuc)   # maske: (H, W) sınıf numaraları
# sonuc: InisNoktasi(x, y, yaricap, skor) ya da None; skor = yaricap / min_yaricap
goruntu_ciz = ciz(goruntu_bgr, maske, sonuc)            # görselleştirme
```

```bash
# Maske klasörü üzerinde iniş noktası seçimi ve süre ölçümü
python3 src/inis_noktasi.py --maskeler cikti/ --goruntuler <jpg klasörü> --cikti inis_cikti/
```

İniş noktası seçimi hem canlı uygulamada hem de test seti değerlendirmesinde (`src/degerlendir.py`) çalışır. Değerlendirmede her tahmin haritasında seçilen noktanın çevresindeki güvenli daire gerçek maskeyle karşılaştırılır ve `sonuc.json` dosyasına `inis_noktasi_bulunan_orani`, `inis_dairesi_tamamen_guvenli_orani` (dairede gerçekte hiç güvensiz piksel bulunmayan noktaların oranı) ve `inis_dairesi_guvensiz_piksel_orani_ort` yazılır.

Hesaplama süresi PC'de tek çekirdekte, 512×512 maskede medyan 1,1 ms (p95 1,5 ms); kartta canlı uygulamada (`--isleme-boyutu 128`, 640×384 görüntü) kare başına ortalama 18 ms'dir. Bu aşama model ile eşzamanlı, ayrı bir iş parçacığında çalıştığı için FPS'i düşürmez.

## Sonuçlar

### Test seti (`test-seti/`, 30 kare, eğitim dağılımı dışı)

Jüri değerlendirmesi bu set üzerinde `olcum/calistir.py` ile yapılır. Kart üzerindeki resmi ölçümde (8-bit, C7x) **mIoU 0,2892** elde edilmiştir; bu ölçüm demo videosunun başında gösterilmektedir. Aşağıdaki ayrıntılı değerler aynı modelin PC'de float olarak çalıştırılmasıyla elde edilmiştir; kart ile PC arasındaki fark 0,5 puanın altındadır.

| | Değer |
|---|---|
| mIoU (6 sınıf), kart (8-bit, C7x) | **%28,9** |
| mIoU (6 sınıf), PC (float) | %29,4 |
| mIoU, gündüz (17 kare) / gece (9 kare) | %34,9 / %16,6 |
| mIoU, drone video kareleri (4 kare) | %20,4 |
| Piksel doğruluğu | %56,6 |
| İniş noktası bulunan kare | 27/30 |
| İniş dairesi gerçekte tamamen güvenli | 20/27 |

Sınıf bazında IoU: düz zemin %43,5, çim %17,2, bitki örtüsü %61,0, su %0,3, yapı/engel %39,1, canlı/araç %15,4.

Doğrulama kümesine göre belirgin düşüş, test setinin eğitim dağılımından bilinçli olarak farklı seçilmesinden kaynaklanır. TU Graz veri seti yalnızca gündüz ve nadir açıyla çekilmiş drone görüntüleri içerirken test setinde bina pencerelerinden eğik açı, gece, kar, sokak aydınlatması ve sıkıştırılmış telefon görüntüleri bulunur. Başlıca hata türleri: gece çimin su olarak sınıflandırılması, pervaz ve çatı gibi düz gri yüzeylerin zemin olarak sınıflandırılması, parke taşının yapı olarak sınıflandırılması ve eğik açıdaki araçların yapı olarak sınıflandırılmasıdır. Test verisinin modele avantaj sağlamaması için set eğitimden tamamen ayrı tutulmuş ve modelin zorlandığı kareler bilinçli olarak dahil edilmiştir.

### Doğrulama kümesi (TU Graz, 82 görüntü, eğitimde kullanılmadı)

Kart ölçümü `olcum/calistir.py` ile alınmıştır.

| | Değer |
|---|---|
| mIoU, kartta (C7x, 8-bit) | **%82,9** |
| mIoU, PC TIDL öykünmesi (8-bit) | %82,9 |
| mIoU, PC float (Resize katmanı çıkarılmadan önceki model) | %83,9 |
| FPS (kartta, C7x, yalnızca model süresi) | 38,5 |
| Gecikme ortalama / p95 (ms) | 25,97 / 26,07 |
| İniş dairesi gerçekte tamamen güvenli (kartta) | %96,3 (82 görüntünün 79'u; nokta her görüntüde bulundu) |
| Güvensiz pikselin güvenli sınıflandırılma oranı (kartta) | %10,1 |

`degerlendir.py` FPS ve gecikmeyi yalnızca model çalışma süresi olarak ölçer (ön işleme, iniş noktası ve kayıt hariç). Kamera dahil uçtan uca hız "Canlı uygulama" bölümünde verilmiştir.

### Etiketsiz ek örnekler (`ek-veri/`, 100 kare)

Test setinde kullanılmayan 62 fotoğraf ve 7 drone videosundan 38 kare. Maske bulunmadığı için mIoU hesaplanamaz; modelin seçtiği iniş dairesi her karede gözle incelenmiştir. Fotoğrafların 57'sinde nokta bulunmuş; bunların 37'si doğru yerde, 16'sı yanlış yerde (çoğunlukla pervaz, duvar ya da çatı), 4'ü belirsizdir; 5 fotoğrafta nokta bulunamamıştır. 38 drone video karesinin tamamında daire açık arazi üzerindedir; ancak bu kareler yalnızca 7 videodan alındığı için birbirinden bağımsız değildir. Bu değerlendirme nitel bir gözlemdir ve etiketli test setindeki ölçümün yerine geçmez. Ayrıntılar `ek-veri/README.md` dosyasındadır.

### Hızlandırıcı ve CPU karşılaştırması

Kartta, aynı 20 doğrulama görüntüsü üzerinde `kartta_dene.py` ile ölçülmüştür:

| | FPS | mIoU |
|---|---|---|
| C7x hızlandırıcı (8-bit, son model) | 35,8 | %81,6 |
| Yalnızca CPU (float, Resize katmanı çıkarılmadan önceki model) | 0,9 | %82,4 |
| C7x, Resize katmanları CPU'da (ara deneme) | 8,8 | %82,0 |

Hızlandırıcı CPU'ya göre yaklaşık **40 kat** hızlıdır; 0,8 puanlık doğruluk farkı 8-bit nicemlemeden kaynaklanır.

### Kart ile PC arasındaki farkın giderilmesi

İlk ölçümlerde kartta elde edilen mIoU, aynı artifacts ile PC'deki TIDL öykünmesinden düşük çıkmıştır (150 epoch modelde kart %78,8, PC yaklaşık %82). TIDL araç sürümü (11_00_06 ve 11_00_00 aynı sonucu vermiştir) ve ön işleme (tüm betiklerde `param.yaml` ile aynı: cv2, INTER_LINEAR, RGB) incelenmiş ve farkın kaynağı olmadığı görülmüştür. Farkın, modelin sonundaki iki ardışık büyütme (Resize) katmanının birlikte C7x'te çalışmasından kaynaklandığı belirlenmiştir. Son Resize katmanı çıkarılıp sınıf kararı (ArgMax) 128×128 çözünürlükte alınarak fark giderilmiş ve model hızlanmıştır: kart ve PC aynı sonucu (%82,9) vermekte, model süresi 34,5 FPS'ten 38,5 FPS'e çıkmaktadır.

## Demo videosu

YouTube bağlantısı: <!-- yükleme sonrası bağlantıyı buraya ekleyin -->

Video, kartın, kameranın ve uygulamanın gerçek ortamda kesintisiz ve kurgusuz canlı çalışmasını göstermektedir. Videonun başında resmi değerlendirme betiği (`olcum/calistir.py`) test seti üzerinde kartta çalıştırılmaktadır.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde yapay zekâ asistanı olarak Claude (Anthropic) kullanılmıştır: ortam kurulumundaki hataların ayıklanması, veri dönüştürme, değerlendirme ve uygulama betiklerinin yazımına destek, dokümantasyonun hazırlanması ve düzenlenmesi. Model eğitimi, deneyler, veri toplama ve etiketleme, kart üzerindeki ölçümler ve tasarım kararları takım tarafından yürütülmüştür.

## Takım ve lisans

- **Takım:** GemVision
- **Takım Kaptanı:** halegnclr
- **Üyeler:** hadiceerdil, IkbalMeryemKaya
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın. Model ağırlıkları (`model/`) TU Graz Semantic Drone Dataset ile eğitildiğinden ayrıca bu veri setinin ticari olmayan kullanım koşuluna tabidir ve ticari amaçla kullanılamaz.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - TU Graz Semantic Drone Dataset, Graz University of Technology, Institute of Computer Graphics and Vision ([https://ivc.tugraz.at/tu\_ivc\_researchproj/semantic-drone-dataset](https://ivc.tugraz.at/tu_ivc_researchproj/semantic-drone-dataset)): yalnızca ticari olmayan amaçlarla (akademik araştırma, eğitim vb.) kullanılabilir, yeniden dağıtılamaz. Repoda bulunmaz; repodaki hiçbir görüntü (`docs/`, `test-seti/`, `ek-veri/`) bu veri setinden değildir.
  - TI / T3 edgeai-tensorlab (ModelMaker, edgeai-benchmark, model zoo; https://github.com/t3gemstone/edgeai-tensorlab): BSD-3-Clause.
  - TIDL araçları ve onnxruntime-tidl (Texas Instruments): TI lisansı.
  - ImageNet ön eğitimli MobileNetV2 ağırlıkları (torchvision): BSD-3-Clause.
  - PyTorch, torchvision: BSD-3-Clause. ONNX Runtime: MIT. NumPy: BSD-3-Clause. OpenCV: Apache-2.0. Pillow: MIT-CMU (HPND).
