# İzah: İHA Görüntüsünde Araç Tespiti ve Takibi

Hizar takımı · T3 Gemstone Challenge EDGE AI (T3GC01) · T3-GEM-O1 (TI AM67A)

Yüksekten bakan bir kameradaki araçları bulur, numaralandırıp takip eder ve yol için araç sayısı, akış hızı ve trafik durumunu (AKICI / YOĞUN / KILITLI) hesaplar. Her şey kartın üzerinde, internet olmadan çalışır; sonuç HDMI ekranda gösterilir.

## Problem ve kullanım senaryosu

Türkiye aktif fay hatları üzerinde bir ülke. Büyük bir depremden sonra hem şehre girmek isteyen yardım araçları hem de şehirden çıkmak isteyen insanlar aynı birkaç yola yüklenir. Hangi girişten kaç aracın alınacağına, hangi yolun kapatılıp hangisinin açılacağına karar verebilmek için o yolda şu anda ne kadar araç olduğunu bilmek gerekir. Bunu kimse sürekli yolda durup sayamaz.

Asıl zorluk, bu bilginin tam da en çok gerektiği anda altyapının çalışmamasıdır: baz istasyonları ve elektrik kesilebilir, internet çekmez. İnternete ya da buluta bağlı bir sistem o anda işe yaramaz. Bu yüzden sistemimizi baştan **internetsiz çalışacak şekilde** tasarladık:

- Kameradan okuma, araç tespiti, takip, yoğunluk hesabı ve ekrana çizim yalnızca kartta yapılır. Buluta görüntü gönderilmez.
- Çalışması için küçük bir kart, bir kamera ve bir ekran yeterlidir.
- Model kartın C7x/TIDL hızlandırıcısında çalışır; kareler gerçek zamana yakın işlenir (aşağıdaki ölçümlere bakınız).
- Görüntü kartın dışına çıkmadığı için kişisel verinin başka yerlere gitmesi de söz konusu değildir.

Aynı çözüm yalnızca deprem için değildir. İnternetin zayıf ya da hiç olmadığı her yerde (kırsal ve dağ yolları, tüneller, uzak kontrol noktaları, sel ya da yangın sonrası kapanan yollar, şebekenin aşırı yüklendiği büyük etkinlikler) aynı şekilde kullanılabilir.

**Hedef kullanım: İHA.** Projenin çıkış noktası, yüksekten yolu izleyen bir İHA'dır; bu yüzden modeli İHA görüntüleriyle (VisDrone) eğittik. Kart ve kamera İHA'nın üzerinde olur. Görüntü İHA'dan hiçbir yere gönderilmez: araç tespiti, takip ve yoğunluk hesabı İHA'daki kartta yapılır. Yer istasyonuna yalnızca sonuç (araç sayısı, akış hızı, durum) gönderilir; bu küçük veri internet olmadan, doğrudan İHA–yer istasyonu bağlantısıyla iletilebilir. Görevli sonucu yer istasyonundaki ekrandan okur.

**Bu projede gösterdiğimiz kısım:** Bu düzeni yerde canlandırdık. Üst geçit, kamerayı ve kartı yolun yukarısında tutan İHA'nın yerine geçti; ekran, sonucun okunduğu yer istasyonunu temsil ediyor. Tespit, takip, yoğunluk hesabı ve ekranda gösterim kartta gerçekten çalışır ve ölçüldü. **İHA'ya montaj, uçuş ve sonucun İHA'dan yer istasyonuna kablosuz iletilmesi bu projede yapılmadı ve test edilmedi.** Sistemin kendisi görüntünün nereden geldiğinden bağımsızdır: `--kaynak` ile USB kamera, video dosyası ya da görüntü klasörü verilebilir.

## Donanım düzeneği

- **Kart:** T3-GEM-O1 (TI AM67A, C7x/TIDL), T3 Gemstone OS Minimal
- **Kamera:** Logitech Brio 100, USB ile bağlı (kartta `/dev/video2`), 640×480
- **Ekran:** 7 inç LCD (1024×600), HDMI ile bağlı; çıktı doğrudan kartın ekran çıkışına çizilir

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 + t3-gem-o1-edgeai 11.0 (SDK 11_00_00). Kurulum bittikten sonra uygulama internet bağlantısı olmadan çalışır.

```bash
cd takimlar/hizar

# 1) Kamera sürücüsü: referans imajda uvcvideo modülü kendiliğinden yüklenir, ek kurulum gerekmedi.
#    apt.txt'deki paket yine de gerekirse şöyle kurulur (yalnızca bu adım internet ister):
grep -v '^#' apt.txt | xargs -r sudo apt-get install -y

# 2) Python paketleri (ek paket gerekmiyor; numpy, opencv, onnxruntime referans ortamda hazır)
pip install -r requirements.txt

# 3) Model paketini (ONNX + TIDL artifacts) model/ içine açar
bash kurulum.sh

# Canlı demo: USB kamera + HDMI ekran (TIDL için sudo gerekir)
sudo python3 src/demo_ekran.py --model model --kaynak 2 --genislik 640 --yukseklik 480

# Video dosyasından işleme (ekransız; çizilmiş video kaydedilir)
sudo python3 src/canli.py --kaynak video.mp4 --cikis sonuc.mp4

# test-seti/ ile değerlendirme (repo kök dizininden)
cd ../..
sudo python3 olcum/calistir.py --takim hizar
```

- `--kaynak 2` kameranın `/dev/video2` olduğu anlamına gelir. Farklıysa `ls /dev/video*` ile bakıp numarayı değiştirin.
- **`sudo` gerekli:** TIDL hızlandırıcısı `/dev/mem` erişimi için root yetkisi ister. Yetkisiz çalışırsa onnxruntime sessizce CPU'ya düşer (çok yavaş). `--cihaz tidl` seçiliyken hızlandırıcı açılamazsa program hata vererek çıkar.
- **Yeniden başlatma sonrası TIDL:** Yumuşak `sudo reboot` sonrasında hızlandırıcının IPC kanalı bazen açılmaz; uygulama CPU'ya düşer ve kare başına ~2,5 sn sürer (`olcum/calistir.py` çıktısında `tidl_hizlandirici: 0` görünür). Bu durumda `sudo poweroff` ile kapatın, tüm kabloları 30 saniye çıkarın ve soğuk başlatın.
- Demoda bölge (ROI) filtresi kullanılmaz; kamera yalnızca yolu görecek şekilde konumlandırılır. [model/roi.json](model/roi.json) test setindeki klipler için yol bölgelerini içerir.
- Kodun ayrıntıları: [src/README.md](src/README.md).

## Model

- **Mimari:** YOLOX-s-lite (TI'nin kart için uyarladığı YOLOX), giriş 640×640, tek sınıf `arac`. ONNX biçimi; kartta TIDL hızlandırıcısı.
- **Dosyalar:** [model/s640_ft_yolox_s_lite_onnxrt_AM67A.tar.gz](model/s640_ft_yolox_s_lite_onnxrt_AM67A.tar.gz) (40 MB, SHA256 `3b9f79060beb5fa20d94e807b918eedbbd63b682f042369e0774d495a43ee23e`), ayarlar [model/model.json](model/model.json).
- **Görev:** nesne tespiti (araç) + çoklu nesne takibi + trafik yoğunluğu.
- **Metrik ve gerekçesi:** Ana metrik mAP@0,5. Yoğunluk durumu, tespit ve takip çıktılarından (araç sayısı, izlerin hızı) kurallarla türetilir; bu yüzden başarımı doğrudan tespit ve takip doğruluğuna bağlıdır ve skoru onlar üzerinden veriyoruz. Durumun canlı çalıştığı demo videosunda gösterilmiştir. Yoğunluk ve akış hesabının temeli araçların doğru bulunmasıdır; yüksekten çekilen görüntüde araçlar küçük olduğundan 0,5 IoU eşiği uygun bir sıkılıktır. Takip için MOTA ve IDF1 de raporlanır. Yoğunlukta hem kaçırılan araç (recall) hem fazladan sayılan araç (precision) önemlidir, ikisi de verilir.
- **Eğitim verisi:** VisDrone2019-DET (7.019 görüntü, İHA'dan). car, van, truck, bus sınıfları tek `arac` sınıfında birleştirildi. Resmi depoda açık bir lisans metni yoktur; üçüncü taraf aynalarda CC BY-NC-SA 3.0 olarak geçer. Veriyi yalnızca ticari olmayan yarışma amacıyla kullandık ve repoda paylaşmadık.
- **Test verisi:** Takımın üst geçitten çektiği 3 videodan 500 görüntü (1920×1080), 6.975 elle düzeltilmiş araç kutusu, 334 araç izi. Ayrıntılar ve etiketleme kuralı: [test-seti/README.md](test-seti/README.md).
- **Eğitim süreci** (ayarlar ve komutlar: [training/README.md](training/README.md)), TI edgeai-modelmaker ile iki aşamada:
  1. COCO ön eğitimli `yolox_s_lite`, VisDrone araç kümesinde 30 epoch eğitildi (**s640**).
  2. s640'ın ağırlıklarından, takımın kendi videolarından alınan 150 kareyle (VisDrone'a eklenerek) 15 epoch **ince ayar** yapıldı (**s640_ft**). ModelMaker doğrulamasında mAP@0,5 0,771'den 0,788'e çıktı.
- **İnce ayarın sonucu:** Kendi test setimizde ince ayar iyileştirme getirmedi: recall aynı kaldı (0,84), precision ve mAP düştü (aşağıdaki tablo). Demo videosu s640_ft ile çekildi; hava koşulları nedeniyle s640 ile yeniden çekilemedi. Videoyla teslim edilen model tutarlı olsun diye s640_ft'yi teslim modeli olarak bıraktık; s640 karşılaştırma için tabloda yer alıyor (SHA256 `4a97a80b378536f00fbd3dfbd527cbeb7665b87c30611da2539d477af631d28b`).
- **Hızlandırıcı ve CPU:** Model INT8 derlendi (`high_accuracy_preset`: eşik 0,05, en çok 500 kutu, 12 kareli kalibrasyon). Model grafiğinin tamamı hızlandırıcıdadır (271/271 düğüm TIDL'de, CPU'da 0 katman). CPU'da çalışanlar: görüntü okuma, yeniden boyutlandırma, ön işleme, kutu çözme, takip (Kalman + Macar eşleştirme), yoğunluk hesabı ve çizim.
- **Hazır model:** Başlangıç ağırlıkları TI edgeai-tensorlab `yolox_s_lite` (COCO); YOLOX (Megvii, Apache-2.0) tabanlıdır.

## Sonuçlar

`test-seti/` üzerinde (500 görüntü), kartta TIDL ile, `degerlendir.sh` kullanılarak ölçüldü. Takip eşikleri 0,5 / 0,6 / 0,1. Precision ve recall güven ≥ 0,25 eşiğinde hesaplanır, mAP eşikten bağımsızdır. `-ha` ekli koşullar `high_accuracy_preset` ile derlenmiştir.

| Model | Giriş | mAP@0,5 (ana) | mAP@0,5:0,95 | Precision | Recall | MOTA | IDF1 | Saf model süresi |
|---|---|---|---|---|---|---|---|---|
| nano (varsayılan derleme) | 416 | 0,4811 | 0,2169 | 0,6856 | 0,5325 | 0,3359 | 0,4987 | ~9,7 ms |
| nano-ha | 416 | 0,5491 | 0,2397 | 0,6408 | 0,5566 | 0,3396 | 0,5183 | 9,72 ms |
| tiny-ha | 416 | 0,5746 | 0,2496 | 0,6046 | 0,6020 | 0,3359 | 0,5079 | 13,06 ms |
| nano-ha, parçalı 2×2 | 416 | 0,5522 | 0,2430 | 0,4447 | 0,6774 | 0,2469 | 0,4994 | ~38,9 ms (4 × 9,72, hesaplandı) |
| nano-ha, tam kare + 2×2 | 416 | 0,5792 | 0,2602 | 0,4042 | 0,7204 | 0,2328 | 0,4869 | ~48,6 ms (5 × 9,72, hesaplandı) |
| s640 | 640 | 0,7582 | 0,4015 | 0,4814 | 0,8390 | 0,4172 | 0,6254 | 39,05 ms |
| **s640_ft (teslim edilen)** | 640 | 0,7454 | 0,3520 | 0,4418 | 0,8434 | 0,3557 | 0,6113 | 38,40 ms |

s640_ft satırı, teslim edilen repodan alınan temiz klonda resmi `olcum/calistir.py` ile ölçüldü (test görüntüleri bulanıklaştırıldıktan sonra); diğer satırlar bundan önce ölçüldü ve yeniden ölçülmedi. Bu iki ölçüm arasında s640_ft'nin mAP@0,5'i 0,7424'ten 0,7454'e değişti. nano ve s640 son kodla ölçüldü; nano-ha, tiny-ha ve parçalı koşullar bir önceki kod sürümüyle (commit `1104266`, takipçi hızlandırması öncesi) ölçüldü. Aynı modellerde MOTA / IDF1 farkı en çok ±0,005'tir; mAP, precision ve recall değişmez.

**Kare işleme süresi** (`sureler.txt`: ön işleme + model + son işleme + takip; diskten okuma, yoğunluk ve çizim hariç; 1920×1080 kareler):

| Model | Ortalama / p95 | FPS |
|---|---|---|
| nano | 42,87 / 51,99 ms | 23,3 |
| s640 | 92,68 / 124,16 ms | 10,8 |
| **s640_ft** | 95,16 / 136,21 ms | 10,5 |

- **Hızlandırıcı etkisi:** nano modelde yalnız CPU'da model süresi ~321 ms, TIDL ile ~9,7 ms; yaklaşık 33 kat hızlanma.
- **Derleme ayarı:** `high_accuracy_preset` mAP@0,5'i nano'da 0,481'den 0,549'a çıkardı (kazancın büyük kısmı eşik ve kutu sayısından).
- **Giriş boyutu:** 416'dan 640'a çıkmak en büyük kazancı getirdi (0,549 → 0,758) ve 39 ms ile hâlâ gerçek zamana yakın.
- **Parçalı çıkarım** (görüntüyü 2×2 parçaya bölme): mAP biraz arttı ama precision düştü ve model süresi 4–5 katına çıktığı için kullanmadık.
- **Sıcaklık (s640_ft):** 1000 kare sonrası 68–70 °C, throttling yok.
- **Canlı demoda ekranda görünen FPS:** yaklaşık 7–10 arasında değişir. Kare işleme süresine kameradan okuma, yoğunluk hesabı ve ekrana çizim de eklendiği için test setindeki 10,5 FPS'ten biraz düşüktür.

Model INT8'e çevrildiği için doğruluk ONNX/CPU sonucundan biraz farklı olabilir; tablodaki tüm değerler kartta TIDL ile ölçülmüştür.

## Veri ayrımı

- **Test seti:** 3 videodan 500 kare (IMG_0722 1:45–2:20, IMG_0720 0:45–1:20, IMG_0735 0:30–1:05). Bu aralıklar eğitimde ve ince ayarda kullanılmadı.
- **İnce ayar kareleri:** 150 kare, takımın beş videosundan. IMG_0722 (48), IMG_0720 (19) ve IMG_0735 (18) test setiyle aynı videolardır, ama test aralıklarının en az 10 sn dışından alındı. IMG_0734 (31) ve IMG_0724 (34) test setinde hiç yoktur. Seçim listesi: [training/liste.csv](training/liste.csv).
- Hiçbir test karesi eğitimde veya ince ayarda kullanılmadı.

## Demo videosu

**Video:** https://youtu.be/kRkP9-rq30c (87 sn, tek parça canlı kayıt)

Karta bağlı USB kamera üst geçitten trafiği canlı izler. Araç tespiti, takip ve yoğunluk durumu (AKICI / YOĞUN / KILITLI) kartın üzerinde, internetsiz hesaplanır ve HDMI ekranda gösterilir. Ekranda model adı (`s640_ft`), araç sayısı, hız, doluluk ve FPS görünür; videoda üç durum da görülür.

- Kamera üst geçitte elle sabit tutuldu.
- Bilgisayar yalnızca karta SSH ile komut göndermek için kullanıldı; kamera okuma, çıkarım, takip ve ekran çıktısı kartta çalıştı.
- Görüntü canlı kamera akışıdır; test seti görüntüleri demoda kullanılmadı, bu nedenle demoda test verisinden gelen bir avantaj yoktur.

## Bilinen sınırlar

- s640_ft'nin precision değeri düşüktür: park halindeki araçlar ve motosikletler fazladan sayılabilir, bu da AKICI / YOĞUN durumunu etkileyebilir. Bu yüzden kamera yalnızca yolu görecek şekilde konumlandırılmalıdır.
- Uzaktaki, yoğun şeritteki araçlar bazen tek kutuda birleşebilir (640×480'de araçlar küçüktür).
- Test setinde KILITLI durumu üretilmedi; bu durum demo videosunda gösterilmiştir.
- TIDL hızlandırıcısı root yetkisi gerektirir (`sudo`).

## Bu yarışmadaki katkı

Proje bu yarışma için sıfırdan geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): kodun yazımında, eğitim ve ince ayar akışının kurulmasında ve test setinin ön etiketlenmesinde yardımcı olarak kullanıldı.

## Takım ve lisans

- **Takım:** Hizar
- **Takım Kaptanı:** [imrann252](https://github.com/imrann252)
- **Üyeler:** [amineerdogan](https://github.com/amineerdogan), [HazalBulut](https://github.com/HazalBulut), [ocean2713](https://github.com/ocean2713)
- **Danışman:** yok
- **Lisans:** Kod MIT lisansındadır ([LICENSE](LICENSE)). Model ağırlıkları, ticari olmayan koşullarla paylaşılan VisDrone verisiyle eğitildiği için CC BY-NC-SA 4.0 (yalnızca ticari olmayan kullanım) altındadır: [model/MODEL_LICENSE.md](model/MODEL_LICENSE.md). Atıflar: [ATIF.md](ATIF.md).
- **Üçüncü taraf kaynaklar:** YOLOX (Megvii, Apache-2.0); TI edgeai-tensorlab / edgeai-modelmaker; VisDrone2019-DET (Zhu ve ark., "Detection and Tracking Meet Drones Challenge", IEEE TPAMI 44(11), 2021); onnxruntime (MIT); NumPy (BSD-3); OpenCV (Apache-2.0). Takip yöntemi ByteTrack makalesindeki fikre dayanır, kod sıfırdan yazıldı.
