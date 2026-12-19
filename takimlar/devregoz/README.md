# Devregoz: geliştirme kartlarında bileşen tespiti ve sayımı

Devregoz, kameranın altına koyduğunuz geliştirme kartına bakar, üzerindeki parçaları bulup sayar ve parçalarına göre hangi kart olduğunu söyler. Bütün hesap T3 Gemstone O1 üzerinde, internete bağlanmadan yapılır.

![Canlı sayfa: Zybo Z7-20 tanındı, 36 parça sayıldı](docs/ekran.jpg)

*Canlı sayfa. Model yeşil karenin içine bakar. Sağda tanınan kart, bulunan ve beklenen parça sayıları ve o anki süreler görünür.*

## Bir bakışta

| | |
|---|---|
| Ne yapar | 14 bileşen sınıfını tespit eder, sayar, dört karttan hangisi olduğunu tanır, eksik ve fazlayı gösterir |
| Nerede çalışır | Tamamı O1 üzerinde, internetsiz |
| Model | YOLOX-tiny-lite, 640×640, INT8, kendi verimizle eğitildi |
| Başarım | mAP@0.5 = **0,968** (45 test görüntüsü, resmî ölçüm betiği, O1) |
| Hız | Tespit başına 45,5 ms; model 26,8 ms |
| Hızlandırıcı | 271 düğümün **hepsi** C7x/MMA'da; yalnız işlemciye göre 54 kat hızlı |
| Sınır | Aynı dört kartla eğitildi ve ölçüldü; başka bir kartta başarım ölçülmedi |

Sınıflar: entegre, pin header, buton, kayar anahtar, DC jak, ses jakı, Ethernet, HDMI, USB-A, USB-B, USB-C, micro USB, soğutucu, jumper takılı header.

### Belgeler

| Konu | Belge |
|---|---|
| Blok diyagramı, modüller, iş parçacıkları, hata ayıklama | [docs/mimari.md](docs/mimari.md) |
| Fiziksel kurulum, veri yolları, akış şeması, modelin çalışması | [docs/sistem-tasarimi.md](docs/sistem-tasarimi.md) |
| Haberleşme paketleri, JSON alanları, çıkış kodları | [docs/haberlesme.md](docs/haberlesme.md) |
| Darboğazlar, hızlandırmalar, bant genişliği, eğitim süreleri | [docs/performans.md](docs/performans.md) |
| Veri, eğitim ayarları, sürümler, derleme | [docs/model-ve-egitim.md](docs/model-ve-egitim.md), [docs/veri.md](docs/veri.md) |
| Ölçüm yöntemi, sonuçlar, komutlar | [docs/olcum.md](docs/olcum.md) |
| Yazılım ve kart testleri, yapılmayan testler | [docs/testler.md](docs/testler.md) |
| Nereden nereye geldik: hatalar ve çözümler | [docs/gelistirme-sureci.md](docs/gelistirme-sureci.md) |
| Kararlar ve değişiklik kaydı | [docs/kararlar.md](docs/kararlar.md), [docs/DEGISIKLIKLER.md](docs/DEGISIKLIKLER.md) |
| Teknolojiler ve sürümler | [docs/surumler.md](docs/surumler.md) |

## Problem ve kullanım senaryosu

Bir laboratuvara kart geldiğinde ya da raftan kart alındığında ilk bakılan şey aynıdır: bu hangi kart, üzerinde olması gerekenler var mı? Bu kontrol çoğu zaman gözle yapılır. Devregoz aynı soruyu kamerayla yanıtlar. Kartı masaya koyarsınız; sistem kartı tanır, parçaları sayar ve beklenenle farkı gösterir. Listeden kart seçmeniz gerekmez.

Hesabı bulut yerine O1'de yapmamızın üç nedeni var. Kartın görüntüsü atölyeden dışarı çıkmaz, internet olmayan yerde de çalışır ve tek bir tespit yaklaşık 50 ms'de biter.

Sistem yalnız **gördüğünü** sayar. Elinizle örttüğünüz bir parça listede eksik görünür; bu, parçanın karttan söküldüğü anlamına gelmez. Kartın elektriksel olarak çalışıp çalışmadığını da söylemez.

## Nasıl çalışır

```mermaid
flowchart LR
  K["USB kamera<br/>MJPEG 720p, 30 kare/sn"] --> C["Yakalama<br/>A53"] --> P["Kesme, küçültme<br/>A53, 17 ms"] --> M["YOLOX-tiny-lite INT8<br/>C7x/MMA, 27 ms"] --> S["Kutu çözme<br/>A53, 1 ms"] --> T["1 sn ortanca sayım<br/>kart tanıma"] --> W["Yerel sayfa<br/>127.0.0.1:8080"]
```

1. Kamera saniyede 30 kare gönderir; uygulama her zaman en yeni kareyi kullanır.
2. Karenin ortasındaki 720×720 alan 640×640'a küçültülür.
3. Model tek geçişte bütün parçaların kutusunu, sınıfını ve güvenini verir.
4. Son bir saniyenin ortanca sayısı alınır; böylece tek karelik hatalar sonucu oynatmaz.
5. Sayılar dört kartın beklenen sayılarıyla karşılaştırılır. Yeterince benzeyen kart tanınır, farklar listelenir; benzemiyorsa "Bilinmeyen kart" yazılır.

### Ne nerede çalışıyor

| Birim | İş |
|---|---|
| USB kamera | Görüntüyü çeker ve MJPEG olarak sıkıştırır |
| O1, Cortex-A53 | Görüntüyü açar ve hazırlar, kutuları yorumlar, sayar, kartı tanır, sayfayı sunar |
| O1, C7x/MMA | Yapay zekâ modelinin tamamını çalıştırır |
| Bilgisayarın tarayıcısı | Yalnız sonucu gösterir |
| RTX 5070 Ti, Ryzen 7 7800X3D | Yalnız geliştirme sırasında: eğitim ve derleme |

### Kullanılan teknikler

| Teknik | Ne için |
|---|---|
| İnce ayar (transfer learning) | COCO ile eğitilmiş modeli az sayıda kendi görüntümüzle bu işe uyarlamak |
| Sentetik görüntü ve veri çoğaltma | Az sayıda duruştan farklı açı, ışık ve zemin üretmek |
| SIFT ve homografi ile etiket taşıma | Bir kez elle çizilen kutuları aynı kartın diğer karelerine aktarmak |
| INT8 sıkıştırma, 16 bit çıkışlar | Modeli hızlandırıcıya sığdırmak, kutu hassasiyetini korumak |
| TIDL ile hızlandırma | Modelin tamamını C7x/MMA'da çalıştırmak |
| Sınıflar arası NMS | Bir parçaya iki ayrı ad verilmesini önlemek |
| Bir saniyelik ortanca sayım | Tek karelik hataların sonucu oynatmasını önlemek |
| Sayımdan kart tanıma | İkinci bir model eğitmeden kartı bulmak |

Ayrıntılı blok diyagramı [mimari](docs/mimari.md), akış şeması ve veri tipleri [sistem tasarımı](docs/sistem-tasarimi.md) belgesindedir.

## Donanım düzeneği

| Parça | Model | Bağlantı |
|---|---|---|
| Uç bilgisayar | T3 Gemstone O1 (TI AM67A: 4× Cortex-A53, 2× C7x/MMA; biri kullanılır) | USB-C PD 9 V / 3 A |
| Kamera | Logitech Brio 100, sabit odak | USB 2.0, MJPEG 1280×720, 30 kare/sn |
| Duruş | Masaya yaklaşık 42 cm yükseklikten dik bakan kol | - |
| Ekran | Herhangi bir bilgisayarın tarayıcısı, yalnız görüntüleme | Ethernet üzerinden SSH tüneli |

İncelenen kartlar: Zybo Z7-20, NUCLEO-H753ZI, Arduino Uno (klon) ve T3 Gemstone O1. O1, kabloları takılıyken ve uygulamayı çalıştırırken de kameranın altına konabilir.

![Kullanılan dört kart](docs/kartlar.jpg)

*Soldan sağa: Zybo Z7-20, NUCLEO-H753ZI, Arduino Uno (klon), T3 Gemstone O1.*

<img src="docs/duzenek.jpg" alt="Düzenek: kitapların üzerindeki USB kamera, altındaki beyaz kâğıt ve önde T3 Gemstone O1" width="420">

*Düzenek: kamera kitapların üzerinden beyaz kâğıda bakar, önde O1. O1'e USB-C güç, Ethernet ve kamera kabloları bağlı.*

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

### 1. Kartı bir kez hazırlama (internet gerekir)

Edge AI paketini, hızlandırıcı overlay'ini ve USB kamera sürücüsünü kurar.

```bash
sudo apt-get update && sudo apt-get install -y git
git clone https://github.com/atahansven/challenge-01.git
cd challenge-01
sudo bash takimlar/devregoz/scripts/kart_kur.sh --kur
sudo reboot
```

### 2. Değerlendirme (kamera gerekmez)

`test-seti/` üzerinde resmî ölçüm; repo kök dizininden çalıştırılır. `degerlendir.sh`'ı internet bağlantısı kapalıyken çağırır.

```bash
cd challenge-01
sudo python3 olcum/calistir.py --takim devregoz
```

Beklenen sonuç: `mAP@0.5` yaklaşık 0,968, `tidl_aktif` 1.

### 3. Canlı uygulama

```bash
sudo su
source /opt/t3-edgeai-env
bash takimlar/devregoz/kurulum.sh                                                    # model dosyalarının SHA256 denetimi
bash takimlar/devregoz/scripts/kart_ortam.sh takimlar/devregoz/model/manifest.json   # ortam denetimi, çıktıda "OK kart_ortam"
ls /dev/v4l/by-id/                                                                   # kamera adını bulma
bash takimlar/devregoz/scripts/demo.sh --kamera /dev/v4l/by-id/<kamera>-video-index0
```

Sayfayı bilgisayardan açmak için ayrı bir terminalde tünel kurulur, sonra tarayıcıda `http://127.0.0.1:8080/` açılır:

```bash
ssh -N -L 127.0.0.1:8080:127.0.0.1:8080 <kullanıcı>@<kart>
```

Sayfa kısayolları: `T` tema, `P` panel, `F` tam ekran.

### 4. Kamerasız deneme

```bash
# Klasördeki görüntüler aynı uygulamada; sayfadan görüntü de yüklenebilir
bash takimlar/devregoz/scripts/demo.sh --kaynak goruntu --goruntu takimlar/devregoz/test-seti/goruntuler
# Tek seferlik: işaretli JPEG ve JSON
PYTHONPATH=takimlar/devregoz/src python3 -m devregoz.annotate --goruntu takimlar/devregoz/test-seti/goruntuler --cikti /tmp/tespit
```

Ek pip paketi yoktur. Sorun çıkarsa: [hata ayıklama tablosu](docs/mimari.md#hata-ayıklama).

## Model

- **Mimari:** YOLOX-tiny-lite (TI edgeai-tensorlab r11.0), giriş 640×640 BGR float32, 14 sınıf; 5,03 milyon parametre, 7,57 GMAC (yalnız evrişim katmanları).
- **Model biçimi:** ONNX (çıkışlar `dets`, `labels`) + TIDL INT8 artifact'leri.
- **Model dosyaları:** `model/model.onnx`, `model/model.prototxt`, `model/artifacts/`, bütünlük için `model/SHA256SUMS`.
- **Görev türü:** nesne tespiti ve sınıf başına sayım.
- **Başarım metriği ve gerekçesi:** mAP@0.5 (COCO 101 nokta, IoU 0,5). Çok sınıflı tespitte kutu konumu, sınıf ve güven sıralamasını birlikte ölçer. Kontrol sayıma dayandığı için bütün sınıfların sayısının aynı anda doğru olduğu kare oranı ek metriktir.
- **Eğitim verisi:** kendi çekimimiz: 1.653 eğitim görüntüsünde 32.757 kutu, 11 doğrulama görüntüsünde 228 kutu (gerçek webcam kareleri, bunların döndürülmüş ve ışığı değiştirilmiş kopyaları, kart kesitlerinden üretilmiş sentetik kareler). Ayrıntı ve etiket kuralları: [docs/model-ve-egitim.md](docs/model-ve-egitim.md), [docs/veri.md](docs/veri.md). Veri seti yayımlanmadı.
- **Test verisi:** `test-seti/` içinde 45 görüntü ve 880 kutu (720×720 JPEG, YOLO etiket). Kareler eğitim, doğrulama, kalibrasyon ve eşik seçiminde kullanılmadı; içerik ve yakın kopya düzeyinde çakışma `training/make_testset.py` ile denetlendi. Kartlar eğitimdeki dört kartla aynıdır, duruşlar ayrıdır. Görülmemiş bir kart ya da farklı bir ortam için başarım ölçülmedi.
- **Eğitim süreci:** dört aşamalı ince ayar (V1 24, V2 7, V3 5 epoch işlemcide; V4 20 epoch RTX 5070 Ti üzerinde). Betikler ve yapılandırma `training/`.
- **Hızlandırıcıya derleme:** edgeai-tidl-tools 11_00_06_00, `advanced_options:c7x_firmware_version=11_00_00_00`, INT8 (ilk katman ve kutu/skor çıkışları 16 bit), 20 karelik sabit kalibrasyon listesi, TIDL OD meta-mimari (YOLOX, tip 6).
- **Hızlandırıcıda / CPU'da çalışan kısım:** modelin 271 düğümünün hepsi C7x/MMA üzerinde, son kutu eleme (NMS) dahil; CPU'da düğüm yok (`training/layer_report.py`). Kamera çözme, ön işleme, çizim, sayım ve HTTP sunucusu A53 üzerinde.
- **Hazır model kullanıldıysa:** COCO ön eğitimli YOLOX-tiny-lite ağırlığı (TI edgeai-modelzoo, BSD-3-Clause) üzerine ince ayar.

### Sürümler

Aynı 45 test görüntüsü, aynı etiketler, ortak 12 sınıf (bilgisayar, FP32):

| Sürüm | Eğitim görüntüsü | Donanım | mAP@0.5 | Kaçan | Yanlış |
|---|---|---|---|---|---|
| V2 | 1.127 | Ryzen 7 7800X3D | 0,889 | 143 | 53 |
| V3 | 1.317 | Ryzen 7 7800X3D | 0,963 | 58 | 37 |
| **V4 (son)** | **1.653** | **RTX 5070 Ti** | **0,991** | **11** | **16** |

V1 dokuz sınıflı ilk denemeydi. Her sürümde neyin neden değiştiği: [docs/gelistirme-sureci.md](docs/gelistirme-sureci.md).

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde, O1'de elde edilen sonuçlar (`sonuc.json`). Sınıf bazında tablo ve yöntem: [docs/olcum.md](docs/olcum.md).

| | Değer |
|---|---|
| mAP@0.5 (14 sınıf) | 0,968 |
| Kesinlik / bulma oranı (canlı eşikte) | 0,966 / 0,969 |
| Bütün sayıları doğru kareler | 38 / 45 |
| FPS | 22,0 |
| Gecikme ortalama / p95 (ms) | 45,5 / 46,1 |
| Model süresi, TIDL ve yalnız CPU, aynı 20 görüntü (ms) | 26,8 ve 1.462 (54 kat) |
| Uygulama belleği, canlı demo (MB, RSS) | 293 |

### Hızlandırıcı ve işlemci karşılaştırması

| | Yalnız işlemci (A53) | Hızlandırıcı (C7x/MMA) | Kazanç |
|---|---|---|---|
| Model | 1.462 ms | 26,8 ms | 54 kat |
| Bir tespit, uçtan uca | 1.485 ms | 45,5 ms | 33 kat |
| mAP@0.5, 14 sınıf | 0,974 (FP32, bilgisayarda) | 0,968 (INT8, O1) | 0,006 kayıp |

Kayıp, modelin 32 bitten 8 bite sıkıştırılmasından gelir. Kutu ve skor çıkışları 16 bit tutularak azaltıldı.

### Canlı deneme

Dört kart elle farklı açılara çevrilerek denendi: en az 3 saniye sabit kalan 26 anın hepsinde kart adı doğruydu, 23'ünde bütün sayılar da doğruydu. Sayfa açıkken görüntü 30 kare/sn, tespit yaklaşık 15/sn.

### Bilinen sınırlar

- **Genelleme ölçülmedi.** Test duruşları eğitimde yoktur, ama kartlar, masa, kamera yüksekliği ve ışık aynıdır.
- **Test seti küçüktür** (45 görüntü), bu yüzden mAP'in belirsizliği yüksektir.
- **En zayıf sınıf jumper'dır:** AP 0,69, 67 jumper'ın 52'si bulundu. Karede ortanca 25×30 pikseldir.
- **Bazı sınıflar tek kartta bulunur:** ses jakı, kayar anahtar ve soğutucu yalnız Zybo'da, USB-B yalnız Uno'da, USB-C yalnız O1'de.
- **Görüş alanı:** yalnız karenin ortasındaki 720×720 alan incelenir.
- **Enerji tüketimi ölçülmedi:** kartta güç sensörü yok, harici güç ölçer kullanılmadı.

## Repo yapısı

```text
takimlar/devregoz/
├── README.md          bu dosya
├── degerlendir.sh     resmî ölçümün çağırdığı betik
├── kurulum.sh         model dosyalarının doğrulanması
├── src/devregoz/      kartta çalışan uygulama ve sayfa
├── model/             ONNX model, derlenmiş C7x/MMA dosyaları, model sözleşmesi
├── training/          veri ayırma, eğitim, dışa aktarma ve derleme betikleri
├── test-seti/         45 test görüntüsü ve etiketleri
├── scripts/           kart kurulumu, canlı uygulama ve kart testleri
├── tests/             kart gerektirmeyen 80 test
└── docs/              belgeler ve görseller
```

## Demo videosu

**https://www.youtube.com/watch?v=DgbMgPhf7uo** (YouTube, liste dışı, 72 saniye, tek çekim)

Videoda önce düzenek ve çalışan O1, ardından canlı sayfa görünür. Zybo Z7-20, NUCLEO-H753ZI, Arduino Uno ve O1 sırayla kameranın altına konur ve çevrilir; sistem her birini kendiliğinden tanıyıp parçalarını sayar. Model O1'de çalışır, bilgisayar yalnız sayfayı gösterir.

Görüntüler canlıdır, test setinden alınmamıştır. Videodaki kartlar eğitimdeki kartlarla aynıdır; video daha önce görülmemiş bir kartta başarım kanıtı değildir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Gemstone, modeller, eğitim, proje planının çıkarılması ve planlanması aşamalarında Claude ve ChatGPT kullanıldı.

## Takım ve lisans

- **Takım:** Devregoz
- **Takım Kaptanı:** atahansven
- **Üyeler:** atahansven (bireysel katılım)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

| Ad | Kullanım | Kaynak | Lisans |
|---|---|---|---|
| YOLOX-tiny-lite COCO ağırlığı | ön eğitim | TI edgeai-modelzoo 11_00_00 | BSD-3-Clause (TI) |
| edgeai-tensorlab / edgeai-mmdetection | eğitim ve dışa aktarma | github.com/TexasInstruments/edgeai-tensorlab r11.0 | BSD-3-Clause (TI), Apache-2.0 (MMDetection) |
| edgeai-tidl-tools | derleme | github.com/TexasInstruments/edgeai-tidl-tools 11_00_06_00 | TI Text File License |
| ONNX Runtime (TI) | kartta çıkarım | t3-gem-o1-edgeai 11.0 | MIT |
| OpenCV | görüntü işleme | kart sistem paketi 4.5.4 | Apache-2.0 |
| NumPy | dizi işlemleri | kart sistem paketi | BSD-3-Clause |
