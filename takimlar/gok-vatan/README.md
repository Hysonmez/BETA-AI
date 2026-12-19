# İHA kamerasında gerçek zamanlı plaka tespiti ve okuma

T3 Gemstone O1'e bağlı kameranın görüntüsünde plakaları bulup okuyoruz. Bu işi art arda çalışan iki sinir ağı yapıyor ve ikisi de baştan sona kartın C7x hızlandırıcılarında çalışıyor. Çıkarım sırasında görüntü kartın dışına çıkmıyor.

![Arayüzdeki test videosunda uygulamanın çıktısı](docs/test_videosu_onizleme.gif)

*Arayüzdeki test videosu. Kutuları ve yazıları uygulamanın kendi çizim kodu çiziyor; bu görüntüyü bilgisayarda ürettik. İki araç aynı marka, model ve renkte. Yeşil çerçeve hedef plakanın kilitlendiğini, kırmızı çerçeve okunan ama hedef olmayan plakayı gösteriyor.*

| Kısaca | |
|---|---|
| Hızlandırıcı | İki ağ zincirli, ikisi de C7x'te: dedektör 157/157, okuyucu 305/305 düğüm |
| Jüri betiği, kartta | `basarili`; 28,1 FPS, gecikme 35,6 ms; C7x işlemciye göre 22 kat hızlı |
| Uçtan uca plaka okuma F1 | **0,8176** (%95 güven aralığı 0,770–0,862); kesinlik 0,921 |
| Okuyucu, gerçek plakalarda | 1.926 gerçek plaka kırpımının %97,4'ü doğru okundu (küme eğitimde kullanılmadı; işlemcide ölçüldü) |
| Canlı kamera, kartta | CSI IMX708, 60 kare/sn; kadrajda plaka yokken saniyede 60 tespit, demo videosunda iki plaka varken 43–48 |
| Eğitim | Dedektörü kendimiz eğittik: ReLU'lu YOLOv8n, 4.114 eğitim + 643 doğrulama görüntüsü; okuyucu hazır model (fast-plate-ocr) |
| Tekrarlanabilirlik | Kartta ve TI öykünmesinde aynı doğruluk; `model.onnx` dosyaları ve test seti betiklerle bayt bayt aynı yeniden üretiliyor |
| Gizlilik | Hedef dışındaki plakalar bulanıklaştırılır, kaydedilmez |
| Kanıtlar | [Şartname maddeleri ve kanıtları](docs/sartname_uyum.md) |

## Problem ve kullanım senaryosu

Otonom bir İHA, operatörün önceden bildirdiği bir aracı izliyor. Sahnede aynı marka, model ve renkte iki araç olabilir. Böyle iki aracı renge ya da şekle bakarak ayıramayız, onları yalnız plakaları ayırır. İHA'nın kameradaki plakaları bulması, okuması ve hedef plakalı aracı seçmesi gerekiyor.

Görüntü önce plaka dedektöründen (ReLU'lu YOLOv8n), sonra plaka okuyucudan (CCT-XS) geçiyor. Ağların arasında ve sonrasında klasik adımlar var: kutu çözme, kareler arası izleme, Türk plaka biçimi denetimi ve çok kareli oylama. Tek karede yanlış okunan bir karakter İHA'ya yanlış aracı seçtirebileceği için bir plakayı hemen kabul etmiyoruz. Aynı izdeki art arda okumaları oyluyoruz ve çoğunluk aynı metni verince plakayı onaylıyoruz.

![Veri akışı](docs/mimari.png)

Çıkarımı neden İHA'nın üstünde yapıyoruz:
- İHA takip kararını her karede verir. Görüntüyü yere gönderip yanıt beklersek bağlantının gecikmesi ve kopmaları uçuş döngüsüne girer. Kartta tespit ağı 9 ms, okuma ağı 12 ms sürüyor ve bir görüntü uçtan uca ortalama 36 ms'de işleniyor.
- Bağlantı kopsa da algı çalışır. Çalışırken internete ya da başka bir bilgisayara ihtiyaç yok.
- Çıkarım için hiçbir görüntü karttan çıkmaz. İzleme arayüzü isteğe bağlı: `--port 0` ile kapanır, `--adres 127.0.0.1` ile yalnız kartın kendisinden açılır.
- Kartın tamamı tam yükte 7,2 W çekiyor. Ayrı hızlandırıcı kartı ya da yer bilgisayarı taşımak gerekmiyor.

### Gizlilik ve kullanım sınırı

Sistemi izinli kullanım için tasarladık: operatör kendi aracının ya da izin aldığı bir aracın plakasını girer. Gizlilik kipinde (`--gizli`) hedef olduğu onaylanmayan her tespit izleme görüntüsünde bulanıklaştırılıyor, hedef dışındaki plakalar da günlüğe ve arayüze yazılmıyor. Kip, uygulama çalışırken arayüzdeki "Gizlilik kipini aç" düğmesiyle de açılabiliyor; açıldığı andan sonra ham kare kaydı da duruyor ve kip yalnız uygulama yeniden başlatılınca kapanıyor. Uygulama görüntü ya da plaka kaydetmiyor. Tek istisna, test verisi toplamak için açıkça verilmesi gereken `--kaydet` seçeneği; bu seçenek gizlilik kipiyle birlikte kullanılamıyor. İzleme arayüzü parola sormadığından yalnız güvenilen yerel ağda açılmalı. Dedektörün hiç bulamadığı bir plakayı ise bulanıklaştıramıyoruz. Bu repodaki test verisinde ve görsellerde gerçek plaka ya da kişi yok (bkz. `test-seti/README.md`). Arayüzdeki test videosu (`docs/test_videosu.mp4`) kendi araçlarımızla yaptığımız gerçek bir çekimden alındı; iki aracın plakasını kare kare kurmaca plakalarla değiştirdik, binadaki kurum adını da bulanıklaştırdık.

![Aynı kare, gizlilik kipi kapalıyken ve açıkken](docs/canli_gizlilik.jpg)

## Donanım düzeneği

![Düzenek](docs/duzenek.png)

| Parça | Model | Bağlantı |
|---|---|---|
| Kart | T3 Gemstone O1 (TI AM67A) | — |
| Kamera | Raspberry Pi Camera Module 3 (Sony IMX708), 1536×864, 60 kare/sn | MIPI CSI-2, CSI0 yuvası; TI donanım ISP'si (`tiovxisp`) |
| Soğutma | AM67A üstünde fan | tam yükte 42–47 °C (fansız 69–71 °C) |
| Güç | USB-C PD 9 V / 3 A ya da DC terminal 5–12 V / 5 A | — |
| İzleme | Aynı ağdaki herhangi bir bilgisayar | tarayıcı, `http://<kart>:8080`; yalnız görüntüler |

- ISP'nin ölçekleyicisi aynı kareden iki çıkış verir: 1280×720 ana kare (okuma kırpımı için) ve 512×288 tespit karesi (dedektörün giriş boyutu). Ölçeklemeyi ISP yaptığı için işlemciye ek yük binmiyor.
- Kartta IMX708 için hazır sürücü yok. Sürücüyü ve ISP ayarını biz uyarladık ve ayrı bir depoda yayımladık: `github.com/muozka/gemstone-o1-imx708`. Bu repodaki uygulama herhangi bir USB (UVC) kamerayla da çalışıyor.
- Değerlendirme için kamera gerekmiyor, `degerlendir.sh` yalnız `test-seti/` ile çalışıyor. Canlı uygulamayı kamerasız denemek için iki video var. Arayüzdeki "Test videosunu oynat" düğmesi `docs/test_videosu.mp4`'ü açıyor: kendi araçlarımızla yaptığımız 9 saniyelik bir çekim. İki araç aynı marka, model ve renkte; onları yalnız plakaları ayırıyor. Bu çekimin kareleri gerçek plakalarıyla dedektörün eğitiminde de kullanıldığı için videoyu ölçüm için değil, uygulamayı denemek için koyduk. `docs/ornek_sahne.mp4` ise programla çizilmiş bir sahne.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# test-seti/ ile değerlendirme (repo kök dizininden; kurulumu da yapar, degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim gok-vatan

# Canlı uygulama (takım klasöründen). İlk çalıştırmada requirements.txt'yi ayrı bir sanal ortama kurar,
# /opt/t3-edgeai-env'i yükler. Görüntü: http://<kartın adresi>:8080
# Sayfadaki "Test videosunu oynat" düğmesi kaynağı uygulamayı kapatmadan docs/test_videosu.mp4'e çevirir, ikinci basış kameraya döner.
cd takimlar/gok-vatan
sudo bash baslat.sh --kaynak video:docs/test_videosu.mp4          # kamerasız deneme (arayüzdeki test videosu)
sudo bash baslat.sh --kaynak usb:0                                # USB kamera
sudo bash baslat.sh --kaynak csi:imx708                           # Camera Module 3 (sürücü kurulu kartta)
sudo bash baslat.sh --kaynak usb:0 --hedef "34 ABC 123" --gizli   # hedef plaka + gizlilik kipi

# Tek görüntü ya da klasör
sudo bash baslat.sh goruntu test-seti/goruntuler/sentetik_002.jpg --cikti /tmp/cikti
```

- Ek sistem paketi gerekmez (`apt.txt` boş). `requirements.txt` yalnız `numpy` ve `opencv-python-headless` sürümlerini sabitler; ONNX Runtime ve TIDL referans ortamdan gelir.
- `kurulum.sh` model dosyalarının SHA-256 özetlerini doğrular ve ortam bilgisini kurulum günlüğüne yazar; model derlemesi yapmaz (derlenmiş TIDL dosyaları repodadır).
- `degerlendir.sh` önce ana değerlendirmeyi yapıp `sonuc.json`'ı yazar, sonra ayrı bir süreçte C7x–işlemci karşılaştırmasını ekler. İkinci adım yarıda kalırsa ana sonuç geçerli kalır. Toplam süre birkaç dakikadır.
- C7x açılamazsa uygulama 5 kez dener, sonra işlemciye düşer ve bunu günlükte ve `sonuc.json`'da (`hizlandirici_c7x: 0`) bildirir.

| Dosya | İçerik |
|---|---|
| `src/plakaoku/` | Çıkarım kütüphanesi: `detector.py` (tespit, DFL + NMS), `ocr.py` (okuma), `plates.py` (Türk plaka kuralları), `tracker.py` + `voter.py` (izleme, oylama), `camera.py` (CSI / USB / video), `runtime.py` (TIDL oturumu), `metrics.py` |
| `src/degerlendir.py`, `src/ek_olcum.py` | Test seti değerlendirmesi ve C7x–işlemci karşılaştırması |
| `src/canli.py`, `src/goruntu.py` | Canlı uygulama ve tek görüntü aracı |
| `src/tests/` | Birim ve bütünleşme testleri (`python -m pytest src/tests`) |
| `training/` | Eğitim, TIDL hazırlık/derleme ve test verisi betikleri |

## Model

- **Mimari:** İki ağ. (1) Plaka dedektörü: YOLOv8n, bütün aktivasyonları ReLU, giriş 512×288, 3,0 M parametre. (2) Plaka okuyucu: CCT-XS (evrişimli gövde + dönüştürücü blokları), giriş 128×64, çıkış 10 karakter konumu × 37 sınıf, 0,57 M parametre.
- **Model biçimi:** ONNX + TIDL derleme çıktıları (`artifacts/`). Dedektör 8 bit, okuyucu 16 bit nicemlenmiştir.
- **Model dosyaları:** Tamamı `model/` altında (toplam 38 MB); dışarıdan indirilen dosya yoktur. Ayrıntı: [model/README.md](model/README.md).
- **Görev türü:** Nesne tespiti + metin okuma (uçtan uca plaka tanıma).
- **Başarım metriği ve gerekçesi:** **Uçtan uca plaka okuma F1'i.** Bir plakayı ancak hem bulunmuşsa (kutu IoU ≥ 0,5) hem de metni karakteri karakterine doğruysa doğru sayıyoruz. Kesinlik = doğru bildirilen / bildirilen plaka, geri çağırma = doğru bildirilen / gerçek plaka. "Bildirilen plaka", sistemin metin ürettiği tespit demek. 60 pikselden dar olduğu için okunmayan ya da Türk plaka biçimi denetiminden geçemeyen tespitler bildirilmiş sayılmıyor, yani kesinliği etkilemiyor; karşılık geldikleri gerçek plaka ise kaçırılmış sayılıyor ve geri çağırmayı düşürüyor. Bu ölçüyü seçtik, çünkü senaryomuzda tek yanlış karakter yanlış araç demek. Karakter oranı gibi kısmi bir doğruluk ya da yalnız tespit başarımı (mAP) burada yanıltıcı olurdu. Kaçırılan plaka ile uydurulan plaka da ayrı ayrı zarar veriyor ve F1 ikisini birlikte cezalandırıyor. Metin tanıma yarışmalarındaki uçtan uca ölçüt de aynı mantıkla çalışır. Bunlara ek olarak tespit AP@0.5, gerçek kutuyla okuma doğruluğu, plaka genişliğine göre geri çağırma, gecikme ve FPS değerlerini de veriyoruz.
- **Eğitim verisi:** Dedektör 4.114 eğitim + 643 doğrulama görüntüsüyle (tek sınıf "plaka", YOLO biçimi) eğitildi. Eğitim bölümü: (a) Roboflow `plate-detection-vh2rk` v2 (CC BY 4.0), 1.167 etiketli görüntü; (b) videolardan alınan 2.947 kare (herkese açık trafik videoları ve kendi çekimlerimiz; İHA kamerası kareleri dört kez yinelenerek ağırlıklandırıldı). Doğrulama bölümü: aynı Roboflow kümesinden 388 görüntü + videolardan 255 kare. Video kareleri öğretmen modelle sözde etiketlendi (güven eşiği ve plaka biçimi süzgeciyle); plakasız karelerin %8'i negatif örnek olarak tutuldu. Veri gerçek plaka içerdiği için paylaşmıyoruz; etiketler yalnız kutulardan oluşuyor, plaka metinleri etiketlere girmedi. Okuyucuyu eğitmedik.
- **Test verisi:** 240 sentetik görüntü (1280×720), 253 kurmaca plaka, 41 plakasız görüntü; nesne tespiti biçimi + plaka metinleri. Gerçek araç, plaka ya da kişi içermiyor. Sabit bir tohumdan üretiliyor ve eğitimde hiç kullanılmadı. Uzaklık 2,3–13,2 m, bakış açısı ±38°, bulanıklık, gürültü ve ışık değişimi içerir. Ayrıntı ve sınırları: [test-seti/README.md](test-seti/README.md).
- **Eğitim süreci:** Windows 11, RTX 3080 Ti, Ultralytics 8.4. Birinci aşama: mimari ReLU ile kurulup öğretmen ağırlıklarından başlatıldı, 120 epok (30 dk), 640 px, toplu iş 48. İkinci aşama: İHA karelerinin eklendiği kümede ince ayar, 30 epok (9 dk). Doğrulama kümesinde (643 görüntü, 814 plaka) kesinlik 0,960, geri çağırma 0,971, mAP50 0,989. Ağı yeniden eğitmemizin nedeni şuydu: SiLU'lu özgün ağ 8 bit nicemlemede C7x'i kilitliyordu. ReLU'lu ağ 8 bitte çalışıyor ve çıkarım süresini 16 bit SiLU'lu hâline göre yarıya indiriyor. Betikler: [training/](training/README.md).
- **Hızlandırıcıya derleme:** TI `edgeai-tidl-tools` 11_00_06_00 (x86 Ubuntu 22.04, `SOC=am67a`), ONNX Runtime `TIDLCompilationProvider`. Modelleri önce TIDL'e hazırlıyoruz (`training/tidl/tidlPrep.py`, `tidlOcrPrep.py`), sonra kalibrasyonla nicemleyip TI öykünmesinde kayan noktalı modelle karşılaştırıyoruz (`tidlCompile.py`, `tidlOcrCompile.py`). Hazırlık adımı depodaki `model.onnx` dosyalarını bayt bayt aynı üretiyor.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Dedektörün 157 düğümünün tamamı (Conv, ReLU, MaxPool, Resize, Concat, Split, giriş ölçeklemesi) C7x'te; kutu çözme (DFL) ve NMS işlemcide. Okuyucunun 305 düğümünün tamamı (Conv, MatMul, Tanh, Sigmoid, dikkat Softmax'ları dahil) C7x'te; yalnız son Softmax + argmax işlemcide. İki ağ da hızlandırıcıya tek alt grafik olarak devrediliyor, yani işlemci ile hızlandırıcı arasında gidip gelme yok. Canlı uygulamada tespit iki C7x çekirdeğinde paralel çalışır. İzleme, plaka kuralları, oylama ve arayüz işlemcidedir.
- **Hazır model kullanıldıysa:** Okuyucu: ankandrew `fast-plate-ocr` 1.1.0, `cct-xs-v2-global-model` (MIT); ağırlıklarına dokunmadık, yalnız grafiğini hızlandırıcı için yeniden düzenledik. Dedektörün başlangıç ağırlığı ve sözde etiket öğretmeni: Semihocakli `turkish-plate-recognition-w-yolov8-onnx-to-engine-cpp` (Apache-2.0).

### Hızlandırıcıya uyarlamada çözülen sorunlar

| Sorun | Çözüm |
|---|---|
| SiLU'lu YOLOv8n 8 bitte C7x'i kilitliyor | Ağ ReLU ile yeniden eğitildi |
| TIDL meta mimarisi Ultralytics çıktısını reddediyor | Grafik 6 baş tensöründe kesildi; DFL + NMS işlemcide, az adaylı hızlı yol |
| SPPF'teki 5×5 MaxPool desteklenmiyor | Eşdeğer iki 3×3 MaxPool |
| Girişin float'a çevrilmesi işlemciyi yoruyor | uint8 giriş; ölçekleme grafiğin içinde, C7x'te |
| Okuyucuda 384 kanallı yama düzleştirmesi öykünmede doğru, kartta yanlış | Yama evrişimi + yoğun katman + SiLU tek evrişimde birleştirildi (kartta ikiye bölme ile bulundu) |
| 16 bitte son Softmax çıktıyı sıfırlıyor | Çıkış logit; Softmax işlemcide |
| Kenar dolgulu MaxPool ve 4 boyutlu Transpose | Slice + Concat + ReLU eşdeğeri; dikkat blokları kafa başına 3 boyutlu |

## Sonuçlar

`test-seti/` üzerinde, `olcum/calistir.py` ile (240 görüntü, 253 plaka).

| | Kartta, C7x (nicemlenmiş modeller) | Kartta, yalnız işlemci (kayan noktalı modeller) |
|---|---|---|
| **Uçtan uca plaka okuma F1** | **0,8176** | 0,8286 |
| Uçtan uca kesinlik / geri çağırma | 0,9208 / 0,7352 | 0,9183 / 0,7549 |
| Tespit AP@0.5 | 0,8555 | 0,9065 |
| Tespit kesinlik / geri çağırma | 0,8504 / 0,9209 | 0,8530 / 0,9407 |
| Okuma doğruluğu (gerçek kutuyla, tam eşleşme) | 0,8063 | 0,8063 |
| Geri çağırma, plaka genişliği ≥ 180 px (40 plaka) | 1,0000 | 1,0000 |
| Geri çağırma, 100–180 px (94 plaka) | 0,8936 | 0,9149 |
| Geri çağırma, 60–100 px (103 plaka) | 0,5922 | 0,6214 |
| Geri çağırma, < 60 px (16 plaka; okunmaz) | 0,0625 | 0,0625 |
| **FPS** | **28,1** | 1,3 |
| **Gecikme ortalama / p95 (ms)** | **35,6 / 49,6** | 777 (ortalama) |

Ölçüm: T3 Gemstone O1, Ubuntu 22.04.5, `t3-gem-o1-edgeai` 11.0, `sudo python3 olcum/calistir.py --takim gok-vatan` (root, internetsiz), 2026-12-15, A53 1,2 GHz (kartın açılış değeri), son kod. Durum `basarili`; kurulum 40 sn, `degerlendir.sh` 279 sn. İki sütun da aynı koşuda ölçüldü; işlemci sütununu `degerlendir.sh`'ın ikinci adımı (`src/ek_olcum.py`) yazar.

Aynı derlenmiş modeller TI'nin PC öykünmesinde de bütün doğruluk ölçülerini kartla birebir aynı veriyor. 12-09'daki koşuda F1 0,8122 idi. Aradaki fark okuyucunun son işlemindeki tek bir değişiklikten geliyor (bkz. "Tasarım kararlarının ölçülen katkısı").

| Hızlandırıcının kazancı (kartta, `src/ek_olcum.py`) | C7x (TIDL) | A53 (işlemci) | Kat |
|---|---|---|---|
| Tespit ağı, saf çıkarım | 9,0 ms | 653 ms | 73 |
| Okuma ağı, saf çıkarım | 12,1 ms | 90 ms | 7,4 |
| Görüntü başına uçtan uca | 35,6 ms | 777 ms | 22 |
| İki C7x'te paralel tespit verimi | 70,3 kare/sn | — | — |

| Canlı uygulama kartta (`src/canli.py`, iki C7x) | Kamera | Tespit | Not |
|---|---|---|---|
| Camera Module 3 (IMX708), CSI + ISP çift çıkış | 60 kare/sn | 60/sn | tespit iş parçacığı kare başına 11,7 ms; kadrajda plaka yokken |
| Aynı düzen, tarayıcı akışı izlenirken | 60 kare/sn | 60/sn | kare başına 15–16 ms |
| Örnek video (`docs/ornek_sahne.mp4`, 30 kare/sn, iki plaka) | 30 kare/sn | 30/sn | iki plaka da oylamayla onaylandı; okuma 20 ms |
| Test videosu (`docs/test_videosu.mp4`, 25 kare/sn, iki araç), tarayıcı akışı açık | 25 kare/sn | 25/sn | hedef plaka kilitlendi; okuma 22 ms; uygulamanın belleği en çok 232 MB |
| Demo videosu: elde tutulan iki plaka, dizüstü tarayıcısı kartın Wi-Fi ağında | 57–60 kare/sn | 43–48/sn | okuma 53–55 ms; videodaki arayüz tablosundan okundu |

Ölçüm koşulları: Kartın Linux'una iki çekirdek açıktı; diğer ikisi İHA'nın uçuş kontrolcüsüne ayrılmıştı ve çalışıyordu. Jüri betiğini ve hızlandırıcı tablosunu A53 1,2 GHz'teyken (açılış değeri) ölçtük. 2026-12-04'te 1,4 GHz'te, o zamanki kodla aldığımız ölçüm 29,5 FPS ve 33,9 ms vermişti. Canlı uygulama tablosunu 1,4 GHz'te ölçtük ve orada sınırı kameranın 60 kare/sn'si belirliyor. 2026-12-19'da kartın açılış hızı olan 1,2 GHz'te, gizlilik kipi açıkken de kamera 60 kare/sn, tespit 59–60/sn verdi (kare başına 13–19 ms). Test videosu satırı da o gün, 1,2 GHz'te alındı. Bellek, uygulama sürecinin en yüksek RSS değeri; Linux'un gördüğü toplam bellek 2,5 GB, yani uygulama bunun %10'undan azını kullanıyor. Dört çekirdeği de boş bir kartta işlemcide kalan adımların daha hızlı olmasını bekliyoruz ama bunu ölçmedik. Doğruluk ölçüleri (F1, kesinlik, geri çağırma, AP) saat hızından ve çekirdek sayısından etkilenmiyor.

- Nicemlemenin bedeli: 8 bit dedektör kayan noktalıya göre 5 plaka daha kaçırır (tespit geri çağırması 0,941 → 0,921); 16 bit okuyucu kayan noktalıyla aynı sonucu verir. Uçtan uca F1 0,011 düşer.
- Yanlış bildirilen 16 plakanın hepsi gerçek plakaların yanlış okunması. Çeldirici tabelalardan hiç plaka bildirilmedi; dedektör bunların bir kısmını kutuluyor ama plaka biçimi denetimi eliyor.
- Hatalar dar (ortalama 70–90 piksel) ve hareket bulanıklığı yüksek (ortalama 5–6 piksel) plakalarda toplanıyor. Hangi koşulda ne olduğunu görmek için `test-seti/kosullar.csv` ile `hatalar.json` eşleştirilebilir. 60 pikselden dar plakaları bilerek okumuyoruz; gerçek videolarda bu boyutta "emin ama yanlış" okumalar gördüğümüz için bu eşiği koyduk.
- Değerlendirme tek kare üzerinden yapılıyor. Canlı uygulamada aynı izin okumaları oylandığından (5 okumada 4 oy) tek karelik hatalar onaya dönüşmüyor.
- FPS ve gecikme, görüntü dosyasının okunması hariç bir görüntünün uçtan uca işlenme süresini gösteriyor: ön işleme, tespit, kutu çözme ve bulunan her plakanın okunması. Görüntüler sırayla, tek akışta işleniyor.

### Güven aralığı

Test setinde 253 plaka var; bu büyüklükte F1 birkaç puan oynayabilir. Görüntüleri yeniden örnekleyerek (bootstrap, 10.000 tur, `src/guven_araligi.py`) kartın 2026-12-15 koşusu için %95 güven aralığını **0,770–0,862** bulduk (F1 0,8176). Betik kartın yazdığı `tahminler.json`'dan aynı F1'i birebir yeniden hesaplıyor. Aşağıdaki tasarım farklarının çoğu bu aralıktan küçük. Bu yüzden her kararı gerçek plaka kırpımlarındaki sonucuyla birlikte tarttık.

### Tasarım kararlarının ölçülen katkısı

Her satırda tek bir kararı değiştirdik, gerisi son hâlinde kaldı. Ölçüm işlemci kipinde, kayan noktalı modellerle, 240 görüntü ve 253 plakada. "Gerçek kırpımda" sütunu aynı kararın Roboflow `plaka-cript` kümesindeki 1.926 gerçek plaka kırpımında (eğitimde kullanılmadı) ne yaptığını gösteriyor.

| Karar | Uçtan uca F1 | Doğru / yanlış bildirilen plaka | Gerçek kırpımda | Sonuç |
|---|---|---|---|---|
| **Son hâl** | **0,8286** | 191 / 17 | 1.875 doğru, 46 yanlış | — |
| Türk plaka biçimi denetimi kapalı | 0,7702 | 191 / 52 | — | Denetim kalıyor; yanlış bildirimleri 52'den 17'ye indiriyor |
| Harf↔rakam düzeltme tablosu açık (önceki sürüm) | 0,8251 | 191 / 19 | 0 doğru kazanç, 1 yanlış fazla | Kaldırıldı; okuyucu harf ve rakamı zaten doğru ayırıyor, tablo eski OCR'dan kalmıştı |
| Biçime bağlı çözme (şablonlar içinde en olası dizi; reddedilen okumayı kurtarır) | 0,8215 | 191 / 21 | +1 doğru (1.771 kırpımda) | Alınmadı; kurtarılan okumaların çoğu yanlış plaka çıkıyor |
| 60 px genişlik eşiği yok | 0,8326 | 194 / 19 | — | Eşik kalıyor; gerçek videolarda bu boyutta emin ama yanlış okumalar gördük. Sentetik sette bize 3 plakaya mal oluyor |

Yanlış okunan plaka İHA'ya yanlış aracı seçtirir. Okunamayan plaka ise canlı uygulamada sonraki karelerde yeniden okunuyor. O yüzden biçime uymayan bir okumayı düzeltmeye çalışmıyoruz, hiç bildirmiyoruz.

### Sınırlar

- Test seti sentetik. Repoda gerçek plaka ve kişi bulunamayacağı için (md. 8) görüntüleri program çiziyor. Okuyucu gerçek kırpımların %97–98'ini doğru okurken sentetik setteki plakaların %81'ini (gerçek kutuyla) okuyabiliyor. Yani sentetik set okuyucu için gerçek kırpımlardan daha zor.
- 60–100 piksel genişliğindeki plakalarda geri çağırma 0,59. Hataların çoğu bu genişlikte ve hareket bulanıklığında. 60 pikselden dar plakaları bilerek okumuyoruz.
- Jüri değerlendirmesi tek kare üzerinden yapılıyor, canlı uygulamadaki çok kareli oylama ölçüye girmiyor.
- Biçim denetimi Türk plakalarına göre. Başka ülkelerin plakaları bildirilmez.
- Test setinde ışık değişimi var ama gece ve kötü hava yok; bunları ölçmedik.

### Aynı modellerle İHA yazılımımızda alınan ölçümler

Bu ölçümleri 2026-11-29 ile 12-04 arasında canlı IMX708 kamerasıyla aldık. Jüri betiğiyle yeniden üretilemedikleri için yalnız bilgi olarak veriyoruz.

| Ölçü | Değer |
|---|---|
| Kamera / tespit hızı | 60 kare/sn / 59–60 tespit/sn (iki C7x paralel) |
| Tespit çıkarımı (C7x, 8 bit; bütün hat çalışırken) | 12,2 ms; aynı ağın 16 bit SiLU hâli 24,8 ms |
| Okuma, kırpım başına (ön işleme dahil) | C7x'te 13,6 ms; kartın işlemcisinde özgün modelle 119,6 ms |
| Okuma doğruluğu, 155 etiketli gerçek plaka kırpımı | %98,06; C7x ile işlemci sonuçları %100 aynı |
| Güç / sıcaklık | tam yükte 7,2 W / 42–47 °C |

## Demo videosu

**Video:** https://www.youtube.com/watch?v=-bf9hNGwqLU

Video 70 saniye, tek çekim ve kurgusuz. Kamera kartın CSI girişine, dizüstü bilgisayar da kartın kendi Wi-Fi ağına bağlı; Wi-Fi menüsünde internet bağlantısı olmadığı görünüyor. Uygulama kart açılınca kendiliğinden başlıyor; canlı görüntüyü ve yanındaki tabloyu (çıkarım motoru, kare hızı, süreler) tarayıcıda izliyoruz. Hiçbir araçta kullanılmayan iki metal plakayı elimizde tutuyoruz ve sistem ikisini de bulup okuyor. Sonra arayüzden gizlilik kipini açıyoruz: plakalar bulanıklaşıyor, listeden çıkıyor ve günlüğe yazılmıyor. Bu çekimde uygulamaya hedef plaka vermemiştik, bu yüzden ikisi de hedef dışı sayılıp gizleniyor. Hedef verilince hedef plaka açık kalıyor (Gizlilik bölümündeki görsel). Videodaki tablonun hızlarını Sonuçlar bölümündeki canlı uygulama tablosunun son satırına yazdık.

## Bu yarışmadaki katkı

Proje, TEKNOFEST 2026 Liseler Arası İHA yarışması (serbest görev) için yaptığımız otonom plaka takip İHA'sından çıktı. O sistem üç karttan oluşuyordu: Raspberry Pi 5 (görü ve görev yazılımı), Hailo-8 (hızlandırıcı) ve Pixhawk (uçuş kontrolü). Dedektör hazır ağırlıklarla Hailo'da, okuyucu Raspberry Pi'nin işlemcisinde çalışıyordu.

Bu yarışma süresinde yaptıklarımız (kart üzerindeki işlerin hepsi 27 Kasım ile 4 Aralık 2026 arasında):
- Sistemi T3 Gemstone O1'e taşıdık: kamera hattını libcamera'dan TI ISP + GStreamer'a, çıkarımı Hailo'dan TIDL'e geçirdik.
- Raspberry Pi Camera Module 3 (IMX708) sürücüsünü ve ISP ayarını karta uyarladık (60 kare/sn).
- Dedektörü ReLU ile yeniden eğitip 8 bit derledik ve iki C7x'te paralel çalıştırdık.
- Okuyucunun tamamını C7x'e taşıdık. Bu sırada TIDL'in kartta yanlış hesapladığı bir katmanı bulup çevresinden dolaştık.
- Bu repodaki bağımsız çıkarım kütüphanesini, canlı uygulamayı, değerlendirme düzenini, kişisel veri içermeyen test setini ve üreticisini yazdık.

## Kullanılan yapay zekâ araçları

Geliştirirken yapay zekâ destekli bir kodlama asistanından çok yararlandık. Onu kod yazarken ve düzenlerken, testlerde, karttaki günlükleri inceleyip hata ayıklarken, model dönüştürme ve ölçüm betiklerinde ve belgelerde kullandık. Tasarım kararlarını, donanım kurulumunu, karttaki denemeleri ve sonuçların doğrulanmasını takım olarak biz yaptık; sorumluluk bize ait.

## Takım ve lisans

- **Takım:** TSO Gökvatan
- **Takım Kaptanı:** @muozka
- **Üyeler:** beş lise öğrencisi; adları başvuru formunda, repoya yazılmadı (şartname md. 8)
- **Danışman:** var
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

| Ad | Kullanım | Kaynak | Lisans |
|---|---|---|---|
| Ultralytics YOLOv8 | Dedektörün mimarisi ve eğitimi | github.com/ultralytics/ultralytics | AGPL-3.0 |
| Semihocakli plaka dedektörü | Başlangıç ağırlığı, sözde etiket öğretmeni | github.com/Semihocakli/turkish-plate-recognition-w-yolov8-onnx-to-engine-cpp | Apache-2.0 |
| fast-plate-ocr, `cct-xs-v2-global-model` | Plaka okuyucu (ağırlıklar) | github.com/ankandrew/fast-plate-ocr | MIT |
| Roboflow `plate-detection-vh2rk` v2 | Dedektör eğitim verisi | universe.roboflow.com/guler-kandeger/plate-detection-vh2rk | CC BY 4.0 |
| Roboflow `plaka-cript` v1 | Okuyucunun TIDL kalibrasyonu ve doğrulaması | universe.roboflow.com/metehan-yasar/plaka-cript | CC BY 4.0 |
| TI edgeai-tidl-tools 11_00_06_00 | TIDL derleme | github.com/TexasInstruments/edgeai-tidl-tools | Texas Instruments lisansı (depodaki LICENSE) |
| ONNX Runtime, ONNX, onnxsim | Çıkarım, grafik düzenleme | github.com/microsoft/onnxruntime, github.com/onnx/onnx, github.com/daquexian/onnx-simplifier | MIT, Apache-2.0, Apache-2.0 |
| NumPy, OpenCV, Pillow | Ön işleme, görüntü okuma, test verisi çizimi | numpy.org, opencv.org, python-pillow.org | BSD-3-Clause, Apache-2.0, MIT-CMU |
| Barlow Semi Condensed | Kurmaca plakaların yazı tipi (`training/test_seti/font/`) | github.com/jpt/barlow | SIL OFL 1.1 |

Dedektör ağırlıkları (`model/tespit/`, `model/kaynak/tespit/`) Ultralytics YOLOv8 ile eğitildiği için AGPL-3.0 koşullarıyla paylaşılır; takımın kendi kodu MIT lisanslıdır.
