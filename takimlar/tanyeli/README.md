# Tanyeli · Kart üzerinde İHA tespiti, takibi ve IMU ile hedefe yönelme

T3 Gemstone O1, uçaktaki USB kameranın görüntüsünde rakip İHA'yı kartın yapay zekâ hızlandırıcısında (C7x/MMA, TIDL) gerçek zamanlı tespit eder ve tek hedefe kilitlenip takip eder; hedefin görüntüdeki yerini kartın kendi IMU'sundan (ICM-20948) ölçtüğü uçak duruşuyla birleştirip kanatçık ve V kuyruk komutu üretir; hedef yokken uçağı dengede tutar.

**Neden farklı?**

- **Kart sorununu çözüp modeli yeniden eğittik:** SiLU katmanları hızlandırıcıyı kilitlediği için model ReLU ile kendi verimizle yeniden eğitildi; 221 düğümün tamamı hızlandırıcıda, yalnız CPU'ya göre ~29 kat hızlı.
- **Kartın tamamını aynı anda kullanıyor:** Kameradan İHA tespiti ve takibi (C7x/MMA), kartın kendi IMU'suyla duruş ölçümü ve dengeleme, tespitli kamera görüntüsünün kartta kaydı ve uçuş kontrolcüsüne 50 Hz yüzey komutu birlikte, internetsiz çalışır. Tespit gösteride ~25 fps, kareden sonuca gecikme ~45 ms.
- **Ölçtük ve sınırlarını yazdık:** 450 resimlik ayrık test setinde mAP@0.5 0,956 (kartta), İHA'sız resimlerde yanlış alarm oranı ve bilinen sınırlar aşağıda.
- **Sonraki hedef havada tespit:** ArduPlane (sabit kanat) karta kuruldu ve hata vermeden çalışıyor. Donanım bağlantıları tamamlanıp yer testleri yapıldıktan sonra iki uçakla havada, bir uçağın diğerini tespit ettiği deneme planlanıyor (aşağıda "Sonraki aşama").

| Kartta ölçülen | |
|---|---|
| İHA tespiti, mAP@0.5 (450 resimlik ayrık test seti) | **0,956** |
| Eğitim verisi | 6.354 etiketli İHA resmi + 1.500 İHA'sız resim (test setinden ayrı) |
| Hızlandırıcıda çalışan düğüm | **221 / 221** (CPU'ya düşen katman yok) |
| Gösteride tespit hızı / kareden tespite gecikme | ~25 fps / ~45 ms |
| İnternet, harici hızlandırıcı, bulut | Yok, çıkarımın tamamı kartta |

![Canlı tespit](docs/canli_tespit.jpg)

```mermaid
flowchart LR
    K[C920 kamera<br/>640×360, 30 fps] --> H[Hazırlama<br/>CPU]
    H --> M[YOLO11s-ReLU<br/>C7x/MMA, TIDL 8 bit]
    M --> C[Kutu çözme + NMS<br/>CPU]
    C --> Y[Yönelme yasası<br/>istenen yatış / burun]
    I[ICM-20948 IMU<br/>kart üstü, SPI] --> D[Duruş süzgeci<br/>jiroskop + ivme]
    D --> Y
    Y -->|MAVLink 50 Hz| F[Cube Orange<br/>kanatçık, V kuyruk]
    C --> E[Canlı ekran + kayıt]
```

## Problem ve kullanım senaryosu

Savaşan İHA görevlerinde uçağın, kamerasında görünen rakip İHA'yı fark edip ona yönelmesi gerekir. Bu döngü (gör → karar ver → kontrol yüzeyini oynat) onlarca milisaniye içinde kapanmalıdır ve uçuşta güvenilir, düşük gecikmeli bir yer bağlantısı yoktur. Görüntüyü yere gönderip yerde işlemek gecikme ve bant genişliği yüzünden uygun değildir. Bu yüzden döngünün tamamı uçaktaki kartta çalışır:

1. **Tespit:** Kamera görüntüsü kartın hızlandırıcısındaki YOLO11s modelinden geçer, İHA kutuları bulunur (`src/yonelme/gosteri.py`).
2. **Duruş:** Kartın üzerindeki ICM-20948'in jiroskobu ve ivmeölçeri tümleyici bir süzgeçle birleştirilip uçağın yatış ve burun açısı hesaplanır (`src/yonelme/imu.py`, `src/yonelme/yonelme.py` içindeki `Durus`).
3. **Takip:** Hedef 3 kare üst üste görülünce kilitlenilir. Sonraki karelerde son konuma en yakın kutu aynı hedef sayılır, uzaktaki başka bir nesneye atlanmaz; hedef 1 saniye görülmezse bırakılır. Ayrı bir takip modeli kullanılmaz (`sec`, `ana`).
4. **Yönelme:** Hedefin görüntüdeki yeri, uçağın yatışına göre ufka döndürülür ve istenen yatış ile burun açısına çevrilir; istenen ve ölçülen açı arasındaki farka göre kanatçık ve irtifa (V kuyruk) komutu üretilir (`komut`).
5. **Dengeleme:** Hedef yokken istenen açılar sıfırdır; kart eğildikçe IMU'ya göre düzeltme komutu verilir.
6. **Komut:** Komutlar 50 Hz'te uçuş kontrolcüsüne MAVLink ile gönderilir (`src/yonelme/servo.py`). Güvenlik için yalnızca kanatçık ve irtifa kanalları oynar, motora hiçbir zaman komut gitmez; uçuş kontrolcüsü MANUAL modda ve motor kilidi kapalı değilse komut gönderilmez.

Aynı anda tespitli görüntü kaydedilir ve yerdeki bilgisayara tarayıcı üzerinden canlı aktarılır (internet gerekmez).

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A), uçağın gövdesinde; referans ortam.
- **Kamera:** Logitech C920 Pro USB kamera, 640×360 @ 30 fps (gösteri) ya da MJPEG 1280×720 @ 30 fps (uçuş kaydı). Odak sabit uzak odağa kilitlenir.
- **Kart üstü sensör:** ICM-20948 9 eksenli IMU (SPI, `/dev/spidev0.3`); ek kütüphane olmadan doğrudan okunur.
- **Uçuş kontrolcüsü ve yüzeyler:** Cube Orange (Pixhawk ailesi; USB, MAVLink), kanatçık ve V kuyruk servoları. Kart, yüzey komutlarını Cube'a RC override olarak verir.
- **Bağlantı:** Kart bilgisayara USB-C ile bağlanır; canlı ekran bu USB ağı (192.168.7.2) üzerinden izlenir.

![Düzenek](docs/duzenek.jpg)

- **İsteğe bağlı:** Ayrı uçuş kontrolcüsü yerine kartın kendisi de ArduPlane çalıştırabilir (kart üstü IMU, barometre ve PWM çıkışlarıyla); kurulum ve pin şeması [docs/ardupilot.md](docs/ardupilot.md).

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Değerlendirme için ek paket gerekmez (requirements.txt ve apt.txt boş).
# Model ve hızlandırıcı için derlenmiş dosyalar repodadır: model/model.onnx, model/artifacts/
# /boot/uEnv.txt içindeki overlays= satırında k3-am67a-t3-gem-o1-edgeai-apps.dtbo bulunmalıdır.

# Gösteri uygulamasının (tespit + IMU + yüzey komutu) Cube Orange ile konuşması için, bir kez (internetle):
sudo python3 -m pip install -r takimlar/tanyeli/src/yonelme/gereksinimler.txt

# Kartın uçaktaki yönünü bir kez öğretme (uçağı düz tut, burnu kaldır, sağa yatır)
cd takimlar/tanyeli/src/yonelme && sudo python3 yonelme.py --yon
# Hesapların sınaması (donanımsız)
python3 yonelme.py --sina

# Gösteriyi çalıştırma (videodaki uygulama). Ekran: http://192.168.7.2:8090
sudo bash baslat.sh            # servolu (Cube Orange USB'de, MANUAL mod, motor kilitli)
sudo bash baslat.sh --kuru     # servosuz: yalnız tespit, duruş ve komut hesabı

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim tanyeli
```

Uçuş kaydedici (kamera kaydı + tespit, açılışta başlayabilir) ayrıca kurulabilir: `sudo bash takimlar/tanyeli/src/kur.sh`, ardından `sudo systemctl start ucus` (canlı görüntü http://192.168.7.2:8081).

## Model

- **Mimari:** YOLO11s (Ultralytics), tek sınıf (`iha`). Kartın C7x yazılımında (SDK 11.0) SiLU ve GELU aktivasyonlu katmanlar hızlandırıcıyı kilitlediği için tüm aktivasyonlar **ReLU** ile değiştirilip model yeniden eğitildi. Giriş boyutu kartta **384×640** (16:9 kamera görüntüsü kırpılmadan, gri kenar doldurmayla).
- **Model biçimi:** ONNX (opset 11), TIDL ile 8 bit derlenmiş.
- **Model dosyaları:** [`model/model.onnx`](model/model.onnx) ve hızlandırıcı için derlenmiş dosyalar [`model/artifacts/`](model/artifacts/).
- **Görev türü:** Nesne tespiti.
- **Başarım metriği ve gerekçesi:** **mAP@0.5** (tek sınıf). Yönelme için asıl soru "kadrajdaki İHA bulundu mu ve yeri doğru mu"dur; komut kutunun merkezinden üretildiği için IoU 0,5 eşiği, uzaktaki küçük hedefte kutunun birkaç piksel kaymasını cezalandırmadan doğru yerde bulmayı ölçer. Ortalama kesinlik, tek bir güven eşiğine bağlı kalmadan hem kaçırılan hem yanlış alarm veren tespitleri hesaba katar; yanlış alarm uçağı boşa yöneltir, kaçırma hedefi kaybettirir. Ek olarak uygulamada kullanılan **0,35 güven eşiğinde kesinlik, duyarlılık ve F1** raporlanır; ikincil metrik olarak FPS ve gecikme ölçülür.
- **Eğitim verisi:**
  - Takımın Roboflow'da etiketlediği **Cherry Dataset v2** (CC BY 4.0): havadan ve yerden çekilmiş sabit kanatlı İHA görüntüleri; eğitimde **6.354** etiketli resim, YOLO biçiminde tek sınıf kutu etiketi.
  - İHA'sız negatif örnekler: **COCO 2017** eğitim setinden **1.500** resim (etiketsiz; yanlış alarmları azaltmak için).
  - Doğrulama: Cherry Dataset'in doğrulama bölümünden 800 İHA resmi + 300 COCO negatifi.
  - Görüntülerin bir bölümü herkese açık YouTube uçuş videolarından alınmış ekran görüntüleridir; bu görüntülerin hakları sahiplerine aittir.
  - Eğitim veri seti repoya konmamıştır.
- **Test verisi:** [`test-seti/`](test-seti/) içinde **450** resim ve **569** İHA kutusu. Cherry Dataset v2'nin **test bölümünden** rastgele (sabit tohum 2026) seçildi; bu bölüm eğitimde, doğrulamada ve hızlandırıcı kalibrasyonunda hiç kullanılmadı. Roboflow bölümleri resim bazında ayırdığı için aynı videodan gelen benzer kareler farklı bölümlere düşebilir; resim benzerliği karşılaştırmasıyla yaptığımız kontrolde test bölümündeki 799 resmin yaklaşık 20'si (%2,5) eğitimdeki bir kareye çok benziyordu. Test setinde döndürülmüş ve birleştirilmiş (mozaik) örnekler de vardır. Biçim: `goruntuler/`, `etiketler/` (YOLO .txt), `siniflar.txt`.
- **Eğitim süreci:** Ortam: Windows 11, NVIDIA RTX 4050 (6 GB), Ultralytics 8.4, PyTorch. Takımın daha önce eğittiği SiLU'lu YOLO11s ağırlıklarından başlayarak ReLU'lu mimaride 9 tur (SGD, lr0 0,005, kosinüs öğrenme hızı, 640 piksel, mozaik son turlarda kapalı), ardından 3 tur ince ayar (lr0 0,002, mozaiksiz). Doğrulama setinde mAP@0.5 0,944, mAP@0.5:0.95 0,633. Betikler: [`training/egit.py`](training/egit.py), bilgisayarda değerlendirme [`training/pc_degerlendir.py`](training/pc_degerlendir.py).
- **Hızlandırıcıya derleme:** [`training/pt_onnx.py`](training/pt_onnx.py) ile YOLO kafası 6 ham çıkışta kesilerek ONNX'e aktarıldı (kutu çözme ve NMS kartta numpy ile yapılır). TI `edgeai-tidl-tools` 11_00_06_00 (`onnxruntime_tidl`) ile Google Colab'da (x86) 8 bit derlendi; kalibrasyon için test seti dışı 20 kare kullanıldı. Defter: [`training/hizlandirici_derle.ipynb`](training/hizlandirici_derle.ipynb), betik: [`training/derle.py`](training/derle.py). Kartı kilitleyen bellek düzenlerini arayan yardımcı: [`training/bellek.py`](training/bellek.py); SiLU'yu tek adımlık işlemle değiştirme denemesi: [`training/aktivasyon.py`](training/aktivasyon.py).
- **Hızlandırıcıda / CPU'da çalışan kısım:** ONNX grafiğinin **221 düğümünün tamamı** tek bir TIDL alt grafiği olarak hızlandırıcıda çalışır (`model/artifacts/onnxrtMetaData.txt`: `numGraphNodes=221`; derleme günlüğü: "Offloaded Nodes - 221, Total Nodes - 221"). CPU'da (ARM Cortex-A53) yalnızca şunlar çalışır: görüntüyü 384×640 giriş tuvaline yerleştirme, 6 ham çıkıştan DFL kutu çözme, eşikleme ve NMS (`src/model_calistir.py`, numpy); ayrıca IMU okuma, duruş süzgeci ve yüzey komutu hesabı.
- **Hazır model kullanıldıysa:** Mimari Ultralytics YOLO11s'tir (AGPL-3.0); ağırlıklar takımın kendi verisiyle eğitilmiştir.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde kartta (T3 Gemstone O1, t3-gem-o1-edgeai 11.0, TIDL hızlandırıcısı) elde edilen sonuçlar (durum `basarili`, 450 resim, 569 İHA):

| | Değer |
|---|---|
| mAP@0.5 | **0,956** |
| FPS | 14,8 |
| Gecikme ortalama / p95 (ms) | 67,4 / 73,7 |
| Kesinlik / duyarlılık / F1 (eşik 0,35) | 0,944 / 0,914 / 0,929 |

Aynı model ve test seti, bilgisayarda yalnız CPU ve 32 bit kayan noktayla: mAP@0.5 **0,959**, eşik 0,35'te kesinlik 0,936 / duyarlılık 0,924. Yani 8 bit kuantizasyonun bedeli mAP@0.5'te yalnızca 0,003 puandır. Değerlendirmedeki süre, test resimlerinin tam çözünürlükten ölçeklenmesini ve mAP için çok düşük güven eşiğiyle (0,01) yapılan kutu çözmeyi de içerir; gösteri uygulamasında hazırlama ayrı iş parçacığında yapıldığından tespit ~25 fps'e çıkar.

Hızlandırıcı ile yalnız CPU karşılaştırması (kartta, aynı model, test setinin ilk 40 resmi, `src/degerlendir.py` ile; CPU'da `artifacts` verilmeden çalıştırıldı):

| | Hızlandırıcı (C7x/MMA, 8 bit) | Yalnız CPU (4× Cortex-A53, 32 bit) |
|---|---|---|
| Kare başına süre (ort. / p95) | **66 / 70 ms** | 1.914 / 2.243 ms |
| FPS | **15,1** | 0,52 |
| mAP@0.5 (40 resim) | 0,937 | 0,944 |

Hızlandırıcı yaklaşık **29 kat** hızlıdır; 8 bit kuantizasyonun doğruluk bedeli bu altkümede 0,007 puandır. Hızlandırıcıdaki süreye CPU'da yapılan hazırlama ve kutu çözme de dahildir. CPU'da gerçek zamanlı (kamera hızında) çalışmak mümkün değildir.

Test setinden örnekler (yeşil: gerçek kutu, kırmızı: model, eşik 0,35):

![Örnek tespitler](docs/ornek_tespitler.jpg)

Gösteri uygulamasında (videodaki ölçümler, kamera 640×360):

| | Değer |
|---|---|
| Kamera | ~27–28 fps |
| Tespit | ~25 fps (kamera, hazırlama, çıkarım ve çizim ayrı iş parçacıklarında) |
| Kareden tespite gecikme (kare alınınca kutular hazır olana kadar) | ~45 ms |
| Yüzey komutu | 50 Hz (IMU her döngüde, tespit geldikçe) |

### Yanlış alarm (İHA'sız resimler)

Modelin eğitiminde kullanılmayan, içinde uçak etiketi olmayan **200 resimde** (COCO 2017 doğrulama bölümünden sabit tohum 2026 ile rastgele seçildi) verdiği yanlış alarmlar:

| Güven eşiği | Yanlış alarm veren resim | Toplam yanlış kutu |
|---|---|---|
| **0,35** (uygulamada kullanılan) | **3 / 200 (%1,5)** | 3 |
| 0,50 | 1 / 200 (%0,5) | 1 |
| 0,70 | 0 / 200 | 0 |

Bu ölçüm **bilgisayarda, işlemcide, 32 bit** modelle yapıldı; kartta yapılmadı. Aynı düzenek test setinin ilk 40 resminde mAP@0.5 0,944 verdi, yani yukarıdaki işlemci sonucuyla aynı. Eğitimdeki İHA'sız örnekler de COCO'dan (farklı bölüm, farklı resimler) geldiği için bu oran, hiç görülmemiş ortamlarda daha yüksek olabilir; eğitim sırasındaki doğrulamada kullanılan 300 COCO resmiyle çakışma ayrıca denetlenmedi. Yanlış alarmlar bir uçurtma ve iki kayakçıdır. Betik: [`training/yanlis_alarm.py`](training/yanlis_alarm.py), resim listesi ve puanlar: [`docs/yanlis_alarm.json`](docs/yanlis_alarm.json).

### Bilinen sınırlar

- **Test seti ile gerçek uçuş arasındaki fark:** Test seti, eğitim verisiyle aynı kaynaktan (havadan çekilmiş İHA görüntüleri) gelir. Kendi uçağımızla yaptığımız ön denemelerde, uçak yerdeyken model hedefi büyük çoğunlukla buldu; gökyüzü arka planında, el kamerasıyla yakından ve alışılmadık açılardan çekilen karelerde ise belirgin şekilde daha az buldu. Yani başarım hedefin boyutuna, açısına ve arka plana bağlıdır ve gerçek uçuş görüntüsünde tablodakinden düşük olabilir. Bunun için kendi uçağımızın görüntüleriyle ve hedefi gökyüzü arka planlarına yerleştirdiğimiz örneklerle eğitilmiş bir sürüm üzerinde çalışılmaktadır.
- **Gösteri yerde yapılmıştır:** Videodaki yönelme ve dengeleme yer gösterimidir; motor hiçbir zaman çalıştırılmaz. Sistemin uçakta, havada (canlı uçuş) denenmesi planlanmıştı; teslim süresine yetişmediği için yapılamadı. Canlı uçuş testleri, sonraki aşamada (final teslimi 21 Ocak 2027) uçuş kayıtlarıyla yeniden eğitilmiş modelle birlikte yapılacaktır.
- **Hız:** Tespit hızı (~25 fps gösteride, ~12 fps uçuş kaydedicide) kamera hızının (30 fps) altındadır; kayıt ve canlı görüntü bundan etkilenmez, komut en yeni tespitten üretilir.

### Sonraki aşama

Teslim edilen sistemde O1 tespiti ve yönelme komutunu üretir, yüzeyleri MAVLink üzerinden ayrı uçuş kontrolcüsü (Cube Orange) oynatır. Final aşamasında ikinci bir uçakta ayrı uçuş kontrolcüsünü kaldırıp ArduPlane ile İHA tespitini **aynı O1 üzerinde** birlikte çalıştırmayı hedefliyoruz. ArduPilot karta kuruldu ([docs/ardupilot.md](docs/ardupilot.md)); hata vermeden çalışıyor. Donanım entegrasyonu ve yazılım geliştirme süreçleri devam ediyor; İHA tespitiyle birlikte tam sistem testi ve uçuş testi henüz yapılmadı. Plan: donanım bağlantılarının tamamlanması, yer testleri, ardından iki uçakla havada, bir uçağın diğerini kart üzerinde tespit ettiği deneme.

## Demo videosu

**https://www.youtube.com/watch?v=4ELuxaKnbls**

Videoda kartın canlı çalışması üç bölümde gösterilir: (1) donanım: kart, C920 kamera, kablolar; (2) hedefe yönelme: kameraya gösterilen İHA görüntüsü kartta tespit edilip kutu içine alınır, hedefin yerine göre kanatçık ve V kuyruk komutu üretilir; (3) IMU ile dengeleme: kart gövdeden çıkarılıp eğilir, kartın kendi IMU'su (ICM-20948) eğimi ölçer ve yüzeyler uçağı düzeltecek yönde oynar. Ekranın altında tespit FPS'i, kamera FPS'i, gecikme ve çıkarımın kartta yapıldığı görülür. Kameraya gösterilen görüntüler test setinde yoktur; test seti yalnızca `degerlendir.sh` ile ölçülen başarım için kullanılır.

Videoda yüzü görünen kişiler takım üyeleridir ve görüntülerinin kullanılmasına onay vermişlerdir.

## Bu yarışmadaki katkı

Takım, TEKNOFEST Savaşan İHA çalışmaları için daha önce SiLU aktivasyonlu bir YOLO11s İHA tespit modeli eğitmişti. Bu yarışma süresinde yapılanlar:

- Modelin O1 hızlandırıcısında çalışmasını engelleyen SiLU/GELU sorununun bulunması, ReLU'lu mimariyle yeniden eğitim ve İHA'sız negatif örneklerin eklenmesi.
- ONNX'e özel aktarım (kafanın kesilmesi), TIDL ile 8 bit derleme ve kartta doğrulama.
- Kart üstü ICM-20948 IMU'nun SPI'den doğrudan okunması, duruş süzgeci, kameradaki hedef yerini ufka göre istenen açıya çeviren yönelme yasası ve Cube Orange'a MAVLink ile yüzey komutu (`src/yonelme/`).
- Tespit, yönelme, kayıt ve canlı ekranı birlikte, kuyruk biriktirmeden çalıştıran gösteri uygulaması; ayrıca açılışta başlayan uçuş kaydedici (`src/ucus.py`).
- Değerlendirme betiği ve test seti.

## Kullanılan yapay zekâ araçları

Claude Code: kod, ölçüm ve belge hazırlığında ve sorun gidermede yardımcı olarak kullanıldı. Test seti başarımı, hız ve gecikme **kartta** ölçülmüştür; yalnızca yanlış alarm testi ve karşılaştırma için verilen 32 bit sonuç bilgisayarda alınmıştır.

## Takım ve lisans

- **Takım:** Tanyeli
- **Takım Kaptanı:** [Hasancan-eng](https://github.com/Hasancan-eng)
- **Üyeler:** [Hasancan-eng](https://github.com/Hasancan-eng), [sevvalhub](https://github.com/sevvalhub), [erkanokg481](https://github.com/erkanokg481)
- **T3 Gemstone Forum profilleri:** [Hasancan](https://community.t3gemstone.org/u/hasancan), [alim.s](https://community.t3gemstone.org/u/alim.s), [erkan_okg](https://community.t3gemstone.org/u/erkan_okg)
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Ultralytics YOLO11 (eğitim), AGPL-3.0: https://github.com/ultralytics/ultralytics
  - Cherry Dataset v2 (takımın Roboflow projesi), CC BY 4.0; YouTube'dan alınan görüntülerin hakları sahiplerine aittir
  - COCO 2017 (negatif örnekler), açıklamalar CC BY 4.0, görüntüler Flickr kullanım koşullarına tabi: https://cocodataset.org
  - TI edgeai-tidl-tools / onnxruntime-tidl (derleme ve çalışma), BSD-3-Clause: https://github.com/TexasInstruments/edgeai-tidl-tools
  - pymavlink (LGPL-3.0) ve pySerial (BSD-3-Clause): gösteri uygulamasının uçuş kontrolcüsüyle haberleşmesi
  - OpenCV (Apache-2.0), NumPy (BSD-3-Clause), ONNX Runtime (MIT)
