# Sisli İHA Görüntülerinde Adaptif İyileştirme ve Derin Öğrenmeyle İnsan Tespiti

Sisli havada İHA görüntülerinden insan tespiti: sisli veriyle eğitilmiş model T3 Gemstone O1 kartında çalışır, sistem sisi algılar ve istenirse görüntüyü iyileştirir.

## Problem ve kullanım senaryosu

Arama kurtarmada İHA görüntülerinde insanlar çok küçük görünür (çoğunlukla 30–110 piksel) ve sis kontrastı
düşürerek onları daha da zor seçilir hale getirir. Sistem, gelen karede sis olup olmadığını ve yoğunluğunu
ölçer ve insanları işaretler. Varsayılan kipte tespit, hız için ham görüntüde yapılır; sis iyileştirme
isteğe bağlı bir kiptir ve etkisi aşağıdaki sonuçlarda karşılaştırılır.

Arama bölgeleri çoğu zaman bağlantının zayıf ya da hiç olmadığı arazilerdir. Bu yüzden çıkarımın tamamı
kart üzerinde yapılır: sunucuya görüntü göndermek gerekmez.

```
kare ──> sis analizi ──┬─ temiz ──> karolara böl ──> tespit ──> kutular ──> ekran: ham görüntü
                       └─ sisli ──> karolara böl ──> tespit ──> kutular ──> ekran: ham görüntü
```

Varsayılan kipte tespit ve ekran ham görüntüdedir. İyileştirme isteğe bağlıdır: `--iyilestirme` tespitte,
`--gosterim uyarlamali` sisli karede yalnızca ekranda uygular.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A). Geliştirmede T3'ün uzaktan erişim kartı ve fiziksel kart kullanıldı.
- **Görüntü kaynağı:** DJI drone'un canlı görüntüsü. DJI RC 2 kumanda görüntüyü Wi-Fi üzerinden RTMP ile karta
  yollar; kart ve kumanda aynı telefon erişim noktasındadır.
- **Ekran:** kart, işaretli görüntüyü USB (Type-C) üzerinden bilgisayara yayımlar; bilgisayar yalnız tarayıcıda
  gösterir, işlem yapmaz.

```
drone ──> RC 2 ──Wi-Fi, RTMP──> T3 Gemstone O1 (MediaMTX ──RTSP──> canli.py) ──USB──> tarayıcı
```

Uygulama USB ve CSI kamera, telefon kamerasının ağ akışı, video dosyası ve görüntü klasörü de kabul eder. CSI
kamera yolu (IMX708) yazıldı, ancak elimizdeki modül kartta tanınmadığı için denenemedi.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Gerekli Python paketleri (NumPy, OpenCV, onnxruntime) `t3-gem-o1-edgeai` paketiyle gelir; ek paket gerekmez.
Kurulumdan sonra uygulama internet bağlantısı olmadan çalışır.

Referans ortam şartnamedeki adımlarla kurulur (bir kez, internet gerekir): `t3-gem-o1-edgeai` ve `git` kurulur,
`/boot/uEnv.txt` dosyasındaki `overlays=` satırının sonuna `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` eklenir ve kart
yeniden başlatılır:

```bash
sudo apt update && sudo apt install t3-gem-o1-edgeai git
sudo nano /boot/uEnv.txt
sudo reboot
```

Hızlandırıcıyı kullanan komutlar `sudo su` ve `source /opt/t3-edgeai-env` sonrasında çalıştırılır
(`olcum/calistir.py` ortamı kendisi yükler).

```bash
# Repoyu karta alın ve takım klasörüne geçin
git clone https://github.com/berkevnl/challenge-01.git
cd challenge-01/takimlar/antares-vision

# Kurulum (requirements.txt, apt.txt, varsa model dosyalarının indirilmesi ve kurulum.sh)
python3 -m pip install -r requirements.txt

# Uygulamayı çalıştırma, takım klasöründen
# (görüntü, klasör, video, akış adresi ya da kamera numarası)
python3 src/pipeline.py --kaynak <kaynak> --goster
python3 src/pipeline.py --kaynak <klasor> --kaydet <cikti_klasoru>
python3 src/pipeline.py --kaynak <kaynak> --iyilestirme birlesim    # sisli karede ham + iyileştirilmiş tespit
python3 src/pipeline.py --kaynak <kaynak> --olcek 1.0               # yüksek irtifa: insanlar çok küçükse

# Kartta canlı tespit; bilgisayardan http://192.168.7.2:8080 ile izlenir (kaynak verilmezse CSI kamera)
sudo bash -c 'source /opt/t3-edgeai-env; python3 src/canli.py --kaynak <akış adresi>'

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim antares-vision
```

### Drone ile canlı kullanım

Canlı yayını kartta karşılamak için [MediaMTX](https://github.com/bluenviron/mediamtx) (v1.22.1, `linux_arm64`)
kullanıldı. Yalnız canlı gösterim için gereklidir; değerlendirme ve diğer kipler onsuz çalışır.

1. Sürüm arşivini indirip kartta bir klasöre açın ve çalıştırın: `./mediamtx mediamtx.yml`
2. Kumanda ile kartı aynı Wi-Fi ağına bağlayın; kartın adresini `ip -br a` ile öğrenin.
3. DJI Fly uygulamasında canlı yayın (RTMP) adresi olarak `rtmp://<kart-adresi>:1935/drone` yazıp yayını başlatın.
4. Takım klasöründe:

```bash
sudo bash -c 'source /opt/t3-edgeai-env; python3 src/canli.py --kaynak rtsp://127.0.0.1:8554/drone --olcek 1.0 --en-buyuk 0'
```

5. Bilgisayarda `http://192.168.7.2:8080` adresini açın. İşlenen her kare `cikti/kayit/` altına yazılır.

Demo çekiminde ekrandaki hız yaklaşık 2–2,5 FPS'tir (kare başına yaklaşık 0,4 saniye). Kumandadan ekrana toplam
gecikme ayrıca ölçülmedi.

## Model

- **Mimari:** TI YOLOX-s-lite (`edgeai-yolox`, ReLU aktivasyonlu; 8,9 milyon parametre, 26,8 GFLOPs), giriş
  640×640, tek sınıf: `human`
- **Model biçimi:** ONNX. Girdi BGR 0–255; çıktı üç ham başlık (p3, p4, p5), çözme ve NMS uygulamada yapılır.
- **Model dosyaları:** `model/model.onnx`; hızlandırıcı için TIDL derleme çıktısı `model/tidl/`
- **Görev türü:** nesne tespiti
- **Tespit düzeni:** kare 0,75 oranında küçültülür, 640×640 karolara bölünür (2688×1512 için 8 karo), tespit ham
  görüntüde yapılır. Kutu boyu görüntü genişliğinin %4'ünü aşan tespitler (araç vb.) atılır; yakın çekimde
  `--en-buyuk 0` ile kapatılır. Küçüğünün %90'ından fazlası örtüşen iki kutudan yalnız güçlü olan kalır. Güven eşiği 0,35; 0,50'nin altı "şüpheli" olarak gösterilir.
- **Başarım metriği ve gerekçesi:** mAP@0.5. Arama kurtarmada önemli olan insanın yerinin bulunmasıdır; küçük
  nesnelerde birkaç piksellik kayma daha sıkı IoU eşiklerini gereksiz yere cezalandırır. Yanında **recall**
  (kaçırılan insanın bedeli yüksektir) ve **precision** (sık yanlış uyarı operatörün güvenini düşürür) raporlanır.
- **Eğitim verisi:**
  - Temel eğitim: HERIDAL ve SARD (CC BY 4.0, Roboflow sürümü) görüntülerinden 640×640 karolar; eğitim 2750,
    doğrulama 550 karo, yaklaşık %10'u insansız. İçerik: temiz, sentetik sisli (hafif/orta/yoğun) ve Fast DCP
    ile iyileştirilmiş karolar. Eğitim ve doğrulama sahne/konum olarak ayrıktır.
  - İnce ayar: yapay zekâ ile üretilmiş görüntülerden 511 ek karo (165 zor negatif; 20 insanlı ve 20 insansız
    görüntüden 346 karo). Zor negatifler, modelin bidon, kaya, hayvan gibi nesneleri insan sandığı yerlerdir.
  - Etiketleme: tek sınıf `human`, sınırlayıcı kutu; insansız görüntü ve karolar boş etiketlidir. Test setinde
    YOLO biçimi (`sınıf xm ym genişlik yükseklik`, 0–1 arası) kullanılır.
  - Amaç insanı doğru tespit etmektir. Sahada insana benzeyen nesneler (bidon, branda, kaya, kütük, hayvan)
    bulunacağı için modelin bunları insan sanmaması gerekir; bu nesnelerin olduğu görüntüler bu yüzden boş
    etiketle eğitime eklendi.
- **Test verisi:** `test-seti/`; 50 gerçek İHA görüntüsü (36 HERIDAL, 14 WiSARD), 196 insan; 40 görüntüde insan var,
  10'u insansız. Sis sentetiktir (temiz, hafif, orta, yoğun). Görüntüler eğitimde, doğrulamada ve kalibrasyonda
  kullanılmadı. Kaynaklar, atıflar ve seçim ölçütleri `test-seti/README.md` içinde.
- **Eğitim süreci:** TI'ın COCO ön eğitimli `yolox-s-ti-lite` ağırlığından 60 epoch (batch 16, mixup kapalı,
  mosaic ölçeği 0,5–1,5; en iyi epoch 35), ardından onda bir öğrenme oranıyla 10 epoch ince ayar. RTX 5060
  Laptop'ta yaklaşık 1 saat ve 11 dakika. Betikler `training/` altında.
- **Hızlandırıcıda / CPU'da çalışan kısım:** model TIDL ile derlenince C7x/MMA'da çalışır; sis analizi,
  iyileştirme, karolama ve NMS CPU'dadır.
- **Hızlandırıcıya derleme:** TI `edgeai-tidl-tools` 11_00_06_00, `c7x_firmware_version` 11_00_00_00, 8 bit.
  Nihai modelin derlemesinde 190 düğümün tamamı C7x'e atandı (1 alt grafik, CPU'da düğüm yok); çıktı
  `model/tidl/` altındadır.
  Nihai model kartta da TIDL ile çalıştırıldı (ölçümler aşağıda).
- **Hazır model kullanıldıysa:** başlangıç ağırlığı TI `edgeai-yolox` COCO ağırlığı; sis odaklı veriyle
  yeniden eğitildi.

## Sonuçlar

### Kart üzerinde (T3 Gemstone O1, TIDL, 8 bit)

**Test seti** (`olcum/calistir.py`, internet kapalı, 50 görüntü, 196 insan, güven 0,35; 19 Aralık 2026):

| Kip | mAP@0.5 | Precision | Recall | FPS | Gecikme ort. / p95 (ms) |
|---|---|---|---|---|---|
| Ham görüntü (varsayılan) | **0,646** | 0,694 | 0,658 | 0,54 | 1858 / 2574 |
| Uyarlamalı iyileştirme | 0,681 | 0,673 | 0,694 | 0,36 | 2750 / 4302 |
| Ham + iyileştirilmiş birleşimi | 0,643 | 0,651 | 0,694 | 0,41 | 2435 / 4283 |

FPS ve gecikme tam kare içindir (karolama, sis analizi, çıkarım ve NMS dahil). Değerlendirmenin tamamı yaklaşık
10 dakika sürdü.

**Hızlandırıcı ve CPU** (aynı kart, aynı girdi, tek 640×640 karo, medyan çıkarım süresi):

| Çalışma yeri | Süre (ms) | Bulunan insan / güven |
|---|---|---|
| C7x (TIDL) | **38,4** | 3 / 0,860, 0,860, 0,830 |
| CPU | 2419,7 | 3 / 0,868, 0,867, 0,846 |

Hızlandırıcı bu ölçümde yaklaşık 63 kat hızlıdır.

**Uçtan uca hızlandırıcı ve CPU** (aynı kart, test setinden 4 görüntü: her sis düzeyinden bir tane; ham kip):

| Çalışma yeri | mAP@0.5 | Precision | Recall | Gecikme ort. (sn) |
|---|---|---|---|---|
| C7x (TIDL) | 0,822 | 0,833 | 0,893 | **2,6** |
| CPU | 0,812 | 0,727 | 0,857 | 81,7 |

Bu dört görüntüde hızlandırıcı uçtan uca yaklaşık 31 kat hızlıdır. Dört görüntü başarım ölçmek için azdır; tablo
süre karşılaştırması içindir.

Ham ölçüm çıktıları, loglar ve diğer örnekler: [`docs/kart-sonuclari/`](docs/kart-sonuclari/).

**Kartta üretilen örnek çıktı** (orta sis; soldan sağa: ham, uyarlamalı iyileştirme, birleşim):

![Kartta üretilen örnek çıktı](docs/ornek-cikti.jpg)

Kaynak görüntü: HERIDAL (IPSAR, FESB Split), CC BY 3.0; sentetik sis eklendi, küçültüldü ve kutular çizildi.

### Bilgisayarda (nicemlemesiz model)

**Test seti** (`degerlendir.sh`, 50 görüntü, 196 insan, güven 0,35):

| Kip | mAP@0.5 | Precision | Recall |
|---|---|---|---|
| Ham görüntü (varsayılan) | **0,681** | 0,713 | 0,709 |
| Uyarlamalı iyileştirme | 0,703 | 0,711 | 0,714 |
| Ham + iyileştirilmiş birleşimi | 0,684 | 0,683 | 0,735 |

Bu kümede iyileştirme kipleri ham görüntüden biraz iyi çıktı. Varsayılan kip, test setine göre ayar yapmamak için
değiştirilmedi.

Aynı kümede ince ayar öncesi modelle karşılaştırma (ham görüntü). Bu tablo ve aşağıdaki bilgisayar ölçümleri
(doğrulama kümesi, büyük görüntüler, ölçek, iyileştirmenin katkısı) kutu boyutu ve iç içe kutu filtreleri
eklenmeden önce alınmıştır:

| Model | AP@0.5 | Precision | Recall | Yanlış alarm | İnsansız 10 görüntüde |
|---|---|---|---|---|---|
| İnce ayar öncesi | 0,691 | 0,696 | 0,689 | 59 | 5 |
| Nihai | 0,676 | 0,702 | 0,709 | 59 | 3 |

Gerçek görüntülerde iki model yakındır.

**Doğrulama kümesi** (550 karo, gerçek görüntüler, güven 0,35; karolar küçültülmeden, 1,0 ölçekte verilir):

| Alt küme | Karo | mAP@0.5 | Precision | Recall |
|---|---|---|---|---|
| Tümü | 550 | **0,774** | 0,769 | 0,719 |
| Temiz | 242 | 0,770 | 0,766 | 0,712 |
| Sisli (ham) | 154 | 0,787 | 0,758 | 0,750 |
| Sisli (iyileştirilmiş) | 154 | 0,769 | 0,789 | 0,702 |
| Yoğun sis (ham) | 52 | 0,759 | 0,710 | 0,731 |

**Büyük gerçek görüntüler** (55 HERIDAL doğrulama görüntüsü, 105 insan, önceden 3000×2250'ye küçültülmüş,
ölçek 1,0, güven 0,35):

| Model | AP@0.5 | Precision | Recall | Yanlış alarm |
|---|---|---|---|---|
| İnce ayar öncesi | 0,718 | 0,503 | 0,810 | 84 |
| Nihai | 0,747 | 0,497 | 0,810 | 86 |

**Doğrulama kümesi kaynağa göre** (güven 0,35):

| Kaynak | Model | mAP@0.5 | Precision | Recall | Yanlış alarm |
|---|---|---|---|---|---|
| SARD (300 karo, 422 insan) | İnce ayar öncesi | 0,771 | 0,740 | 0,713 | 106 |
| SARD | Nihai | 0,770 | 0,838 | 0,699 | 57 |
| HERIDAL (250 karo, 251 insan) | İnce ayar öncesi | 0,798 | 0,707 | 0,789 | 82 |
| HERIDAL | Nihai | 0,776 | 0,682 | 0,753 | 88 |

İnce ayarın kazancı yapay görüntülerde büyüktür. Gerçek görüntülerde karışıktır: SARD'da yanlış alarm yaklaşık
yarıya iner, HERIDAL karolarında başarım biraz geriler.

**Tarama ölçeği.** Model, insanların uzun kenarı yaklaşık 55 piksel olan karolarla eğitildi. Ölçek, geliştirme
sırasında kullanılan yapay görüntü kümesinde (repoda değil; insanlar yaklaşık 100 piksel) seçildi (güven 0,35):

| Ölçek | Karo (2688×1512) | AP@0.5 | Precision | Recall | Yanlış alarm |
|---|---|---|---|---|---|
| 1,0 | 15 | 0,888 | 0,778 | 0,892 | 26 |
| **0,75 (varsayılan)** | 8 | 0,909 | 0,810 | 0,922 | 22 |
| 0,5 | 6 | 0,878 | 0,838 | 0,863 | 17 |
| 0,75 + 0,5 | 14 | 0,934 | 0,756 | 0,941 | 31 |

Bu sayılar sahadaki başarım değildir: ince ayarda aynı tür yapay görüntüler kullanıldı. İnsanlar karede 55
pikselden küçükse küçültme zararlıdır ve `--olcek 1.0` verilmelidir.

**İyileştirmenin katkısı** (ince ayar öncesi modelle, 165 HERIDAL görüntüsü, sentetik sis, güven 0,40):
ham görüntüde recall 0,831 ve 239 yanlış alarm; ham + iyileştirilmiş birleşiminde 0,834 ve 387. Model sisli
veriyle eğitildiği için sisi gidermek tespiti belirgin iyileştirmedi; bu yüzden tespit ham görüntüde yapılır,
sis giderme operatörün gördüğü görüntü içindir.

**Denenip kullanılmayanlar**

- **Daha önceki ince ayar denemeleri:** biri doğrulama mAP'ini düşürdü, biri yanlış alarmı azaltırken recall'ı
  düşürdü, biri doğrulamada geriledi.
- **YOLO26n ve YOLOv8s (Ultralytics):** bilgisayarda benzer doğruluk verdiler, derlendiler ama kartta TIDL ile
  çalışırken takıldılar.

**Bilinen sınırlar**

- Gerçek görüntülerde her 10 insandan yaklaşık 3'ü kaçar; sistem operatöre yardımcıdır, yerini tutmaz.
- İnce ayar yapay görüntülerde büyük kazanç sağladı, gerçek görüntülerde belirgin bir kazanç sağlamadı.
- Nihai model ile ince ayar öncesi model arasındaki seçim, bu test setindeki görüntüleri de içeren
  karşılaştırmalara bakılarak yapıldı.
- Test seti küçüktür (50 görüntü) ve ağaç altında ya da eğik çekilmiş zor kareleri az içerir.
- Geniş gerçek sahnelerde precision düşüktür (HERIDAL'de yaklaşık 0,50): kaya, çalı ve gölgeler insan
  sanılabilir.
- Yan yana duran insanlar tek kutu olabilir; zeminle aynı tonda giyinmiş yatan insanlar ve yoğun siste uzaktaki
  insanlar kaçabilir.
- Sis ölçümleri sentetik ya da yapay sisle yapıldı; gerçek sisli görüntüyle doğrulanmadı.
- Bazı yoğun sisler daha hafif sınıflandırılır.
- Canlı akışla deneme niteldir: etiketli veri olmadığı için canlı görüntüde doğruluk ve gecikme ölçülmedi.
- Karşılaştırma görüntülerinde (`degerlendir.sh` çıktısı) iyileştirme karo karo uygulandığı için karo sınırları görünür; canlı ekranda (`pipeline.py`) kare tek parça iyileştirilir.
- Güveni 0,50'nin altındaki tespitler operatör kontrolü gerektirir.

## Demo videosu

**[YouTube: T3 Gemstone O1 üzerinde drone görüntüsünden canlı insan tespiti](https://youtube.com/shorts/mmKawC_PYB8)**
(liste dışı, 86 saniye, kesintisiz)

Kart, düzenek ve canlı tespit ekranı birlikte görünür. Görüntü çekim sırasında drone'dan gelir; eğitim, doğrulama
ya da test verisinde yoktur.

## Bu yarışmadaki katkı

Proje, HERIDAL ve SARD üzerinde karanlık ve sis için yaptığımız önceki insan tespiti çalışmasından
türetildi. Bu yarışmada: kapsam sise daraltıldı; veri seti sis yoğunluklarına göre yeniden üretildi;
hızlandırıcıda çalışabilen modele geçilip yeniden eğitildi; sis analizi, karolu tespit, kopya kutu ayıklama
ve ekran gösterimi yazıldı; PyTorch gerektirmeyen kart uygulaması hazırlandı ve T3 Gemstone O1'e taşıma
yapıldı.

## Kullanılan yapay zekâ araçları

- **Claude Code (Anthropic):** kod yazımı, deney ve ölçümlerin yürütülmesi, kart denemeleri ve dokümantasyon.
- **Yapay zekâ görüntü üretimi:** ince ayar, ölçek seçimi ve TIDL kalibrasyonunda kullanılan hava görüntüleri. Google Nano Banana 3 ile üretildi.

## Takım ve lisans

- **Takım:** ANTARES Vision
- **Takım Kaptanı:** berkevnl
- **Üyeler:** yYusufAk
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - TI `edgeai-yolox` (BSD-3-Clause), Megvii YOLOX tabanlı (Apache-2.0): eğitim kodu ve başlangıç ağırlığı
  - SARD (Roboflow, `sard/sardd`): CC BY 4.0
  - HERIDAL (IPSAR, FESB Split): eğitim ve test görüntüleri; CC BY 3.0 Unported (test), CC BY 4.0 (eğitimde
    kullanılan Roboflow sürümü). Değişiklikler: karolama, kırpma, sentetik sis.
  - WiSARD (University of Washington): test görüntüleri; MIT, telif bildirimi ve lisans metni
    `test-seti/README.md` içinde. Değişiklikler: sentetik sis, yüz bulanıklaştırma, yeniden etiketleme.
  - NumPy (BSD), OpenCV (Apache 2.0), onnxruntime (MIT)
  - MediaMTX (MIT): yalnız canlı gösterimde yayın sunucusu; repoda bulunmaz
