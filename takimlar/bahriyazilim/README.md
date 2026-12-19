# Bahrirota AQUA V7.5

**bahriyazılım** · T3 Gemstone Challenge 1 · Edge AI

[**Bahrirota AQUA V7.5 demosunu YouTube’da izle**](https://youtu.be/oW19TDy5qk4) · O1-11 · TIDL8 · Canlı HDC2010 ölçümü

**Sintinedeki su yükselirken ne kadar önce haber verebiliriz?** AQUA, sabit kamera görüntüsündeki su çizgisini izler. Seviye, yükselme hızı ve hız korunursa deney eşiğine kalan süreyi gösterir.

Kontrollü üç dolumda ilk ön uyarı, cetveldeki yaklaşık geçişten **7–15,2 saniye önce** geldi. Bunlar geliştirme gözlemleridir. Ana ölçüm setinde yedi yapay dizi var. Ayrıca tek gerçek dolumun anonim kesitini ve yeni senaryo üreticisini paylaşıyoruz. Gerçek ortamda güvenilirlik henüz doğrulanmadı.

## [Sıcaklık tahmini ve ısınma uyarıları](docs/v75/README.md)

**O1-11 üzerinde yeni 10 dakikalık ölçüm** · 600 canlı HDC2010 örneğinde 561 ortak hedefi karşılaştırdık. V7.3’e göre 30 saniyelik sıcaklık tahmininin ortalama mutlak hatası 0,1059 °C’den 0,1055 °C’ye düştü (%0,4 azalma). Farkın yaklaşık %95 aralığı sıfırı içerdiği için kalıcı bir kazanım gösteremiyoruz. Son ölçümü korumanın hatası 0,1104 °C oldu.

V7.3 yedi sıcaklık artışının altısını, V7.5 ise yedisini de önceden haber verdi. İki sürümde de karşılıksız uyarı veya yarım kalan değerlendirme penceresi yoktu. V7.5’in ortanca ön uyarı süresi 2 saniyeydi. Bunlar yazılımın sıcaklık artışı kuralına göre ölçüldü. Bağımsız tehlike etiketi yok.

**Önceki 30 dakikalık geliştirme kaydı** · Yedi karşılıksız ısınma uyarısı sıfıra düştü. Yakalanan artış sayısı 14/15’ten 15/15’e çıktı. Ortanca ön süre 2,5 saniyeden 2,0 saniyeye kısaldı. Bu kayıt ayar seçiminde kullanıldı.

## [30 dakika yanlış alarm testi ve ağın katkısı](docs/v74/README.md)

O1-11 üzerinde 30 dakika boyunca eşiği aşmayan 9.000 yapay kareyi gerçek zamanlı işledik. **0 yanlış kesin alarm, 0 sanal pompa başlangıcı ve 1 karşılıksız ön uyarı** gözledik. Uyarı 14,2 sn açık kaldı. Ayrı 60 çift yapay senaryoda TIDL8 ile 60 geçişin tamamını yakaladık. Eşik altındaki 60 duruşun hepsinde ön uyarı verildi, hiçbirinde kesin alarm oluşmadı. Duruştan sonra uyarılar ortanca 2,0 sn içinde geri çekildi.

Aynı senaryoları yerel CPU’da da çalıştırdık. Ağ katkısını kapattığımızda ±0,5 cm içindeki isabet sayısı 10.800 karede 10.134’ten 9.917’ye düştü. Nötr çıktıya göre kazanç yalnız 8 kare ve nötr çıktının ortalama hatası daha düşük. TIDL8 üzerinde gerçek A3K kesitinde 42 etiketin tamamı her kolda tolerans içinde. Ağ, okuma sayısını 323’ten 330’a çıkardı. A3K geliştirme verisidir. Bağımsız gerçek su testi henüz yok.

30 dakikalık akış sırasında HDC2010'dan 1.800 yeni canlı ölçüm aldık. 1.761 hedefte son değeri korumaya göre 30 saniyelik nem tahmin hatası %19,6 azaldı, sıcaklık hatası %4,3 arttı. Tüm örnekler eğitim aralığı dışındaydı. Bu ileriye dönük sınama yalnız aynı kartın yeni zaman dilimini kapsıyor.

[Deney planı](docs/v74/plan.md) · [Kart ve CPU sonuçları](docs/v74/ozet.json) · [Yarım saatlik grafik](docs/v74/akis.svg) · [Yansıma örneği](docs/v74/deney26.svg)

## O1 üzerinde neyi doğruladık?

**Kartın kendi HDC2010 sensörüyle sıcaklık ve bağıl nemi canlı izliyoruz.** Aynı anda kayıtlı su görüntüsünü O1'de işliyoruz. İki kaynak ayrı. Su seviyesini boş kap görüntüsüyle karşılaştıran ağ ve optik takip birlikte hesaplıyor. Panel sıcaklık eğilimi ve nem modeliyle 30 saniye sonrasını tahmin ediyor. Sanal fan ve pompa ölçümleri kullanıyor.

| [V7.3 · 19 Aralık O1-11](docs/v73/README.md) | Sonuç | Kapsam |
|---|---|---|
| [Resmî değerlendirme betiği](docs/v73/sonuc.json) | 430/430 görünür kare ±0,5 cm içinde, MAE 0,0812 cm | 500 yapay kare, 35,00 FPS, 500 doğrulanmış TIDL8 çağrısı |
| [A3K ve eşzamanlı HDC2010](docs/v73/a3k.json) | 330/349 okuma, 42/42 etiket, MAE 0,1135 cm | Kayıtlı tek dolum, 71 canlı sensör örneği |
| [Pompanın etkisi](docs/v73/debi-tidl8.json) | Tahliye yokken 15,50 cm üst sınırına ulaşıldı. 1 cm/sn tahliyede tepe 12,27 cm oldu | Aynı sanal tank, dört kapasite |
| [Görüntü donduğunda](docs/v73/lab-tidl8.json) | Dolum sürerse kesin alarm 6,4 sn gecikti. Durursa pompa çalışmadı | İki senaryoda da 12. saniyede koşullu uyarı |
| [Ağın ek katkısı](docs/v71/cift.json) | 0,1289 → 0,1137 cm MAE | Aynı takipte sabit −24 ve gerçek ağ çıktısı, CPU |

**30 saniye sonraki sıcaklık ve nemi tahmin edebiliyor muyuz?** [Önceki üç dakikalık kayıtta](docs/v73/stats.json) 141 hedefte son ölçümü korumaya göre sıcaklık hatası %7,3, nem hatası %20,2 azaldı. İki farkın da yaklaşık %95 aralığı sıfırı içeriyor. 180 ölçümün tamamı eğitim aralığının dışındaydı. [V7.2 eşzamanlı deneyinde](docs/v72/README.md) nem hatası %11,6 artmıştı. Panel eğitim aralığından çıkıldığını gösteriyor. Nem tahminini pompa kararında kullanmıyoruz.

**Nerede zorlanıyoruz?** Benekli kapta kuru referans olmadan standart yol güvenilir ölçüm üretemiyor. A3K tasarım sırasında kullanıldı. Gözlenen kazanımlar tekne üzerindeki bağımsız bir testle henüz doğrulanmadı. Nem tahmini deneyseldir. [Ölçümler, ham veriler ve sınırlar](docs/v73/README.md)

### Jüri için hızlı tekrar

Python 3.11 ve [yerel bağımlılıklar](requirements-mac.txt) ile takım dizininde çalıştırın.

```bash
python3 -B training/kanit73.py
python3 -B training/kanit74.py
python3 -B training/kanit75.py
python3 -B -m unittest discover -s tests
python3 -B src/server.py --open --ida
```

İlk komut A3K, sekiz senaryo, dört tahliye ayarı ve sensör tahminlerini CPU üzerinde tekrarlar. Kartta alınan TIDL8 kayıtlarını da denetler. İkinci komut 30 dakikalık akışı, eşli deneyleri ve yeni sensör tahminlerini kontrol eder. Üçüncü komut iki sıcaklık yöntemini aynı veride yeniden hesaplar. Yerel görüntü deneyini de sıfırdan çalıştırmak için `python3 -B training/kanit74.py --cpu` kullanın. [Kartta canlı deney adımları](docs/v73/README.md) · [3D İDA ve veri kaynakları](docs/v7/README.md) · [Kamera donması ve ısınma uyarıları](docs/v71/README.md) · [Önceki üç dolum](docs/v6/README.md) · [Çift görüntü ağı](docs/cift/README.md)

3D İDA panelinde su simülasyondur. Ortam verisi simülasyon, geçmiş kayıt veya canlı sensörden seçilebilir. Kamera donması senaryosunda iki saniye değişmeyen görüntü geçersiz sayılır. Sensör kesintisinde eksik değerler yapay veriyle doldurulmaz. Panel fiziksel komut göndermez.

### AQUA-Net hangi koşullarda işe yarıyor?

Mac CPU’da aynı üreticiden 1.500’er eğitim örneği kullanan iki modeli karşılaştırdık. Çizgi seçimi ve takip kuralları aynı kaldı. [Deneyler, kod ve sınırlamalar](docs/v59/README.md).

| Deney | AQUA-Net | Doğrusal filtre |
|---|---:|---:|
| Yedi yapay dizide ±0,5 cm isabet | 430/430 | 428/430 |
| Okunan karelerde ortalama mutlak hata | 0,081 cm | 0,160 cm |
| Yapay düşük ışıkta isabet | 60/60 | 0/60 |
| Yapay benekli fonda isabet | 0/60 | 1/60 |

**Gerçek benekli kapta kuru referans belirleyici.** A3 kısa kesitinde standart yöntem 349 ölçüm karesinden hiçbirinde seviye üretemedi. Boş kap referansıyla 323 okuma alındı. Ağ açıkken, kapalıyken ve ağ çıktıları karıştırıldığında aynı 42 etikette 42 isabet elde edildi. Bu deney ağın gerçek ortamda üstünlüğünü göstermiyor.

### Eşik bildirimi ve erken uyarı

V5.9, ağın tahmin ettiği satırı eğitimdeki koordinata geri çevirirken bir satırlık kaymayı giderir. Model ve 12 cm eşiği aynı kaldı. 1.475 yapay RGB karede dalgalı dolum için **15 sn erken** uyarı geldi. Aralıklı dolumda önceden kaçan eşik bildirimi, 82,0 sn’deki geçişten **0,8 sn sonra** geldi. Döngü tahmini açıkken ayrıca **8,8 sn erken** koşullu uyarı oluştu.

Panel ve çevrimdışı değerlendirmede döngü tahmini kapalı başlar. Açıldığında son dolumu iptal edilen 20 yapay dizinin 20’sinde yanlış koşullu ön uyarı oluştu. Hiçbirinde eşik bildirimi verilmedi. [Varsayılan ayar, iptaller, stres testi ve tekrar komutları](docs/v59/README.md) · [Önceki V5.8 deneyleri](docs/v58/README.md)

### Önceki optik yöntemi karşılaştırın

![AQUA ile cetvel ölçümlerinin karşılaştırması](docs/a3k/dolum.svg)

Boş kapla başlayan iki aşamalı dolumda **40,0 sn’de ön uyarı** geldi. Cetveldeki 12 cm geçişi yaklaşık 49–51 sn arasındaydı. Eşik bildirimi 53,6 sn’de geldi. Mac CPU’da aynı 42 görsel etikette ±0,5 cm isabeti yeni optik düzeltmeyle 39’dan 42’ye çıktı. Bu kesitte ağ kapalıyken de 42 isabet var. Tek çekimdeki geliştirme ölçümü bağımsız saha başarısını göstermiyor.

Takım klasöründe `python3 -B src/saha.py --motor cpu --out sonuclar-a3k` komutuyla dört yöntemi karşılaştırın. [Cetvel görüntüleri, sonuçlar ve sınırlamalar](docs/a3k/README.md) · [Girdi ve etiketler](test-seti/gercek)

[Gerçek görüntü deneyi](docs/o1-03-v56/README.md) · [V5.5 gölge geçişi](docs/o1-03-v55/README.md) · [V5.4 renkli gölge ve su karşılaştırması](docs/o1-03-v54/README.md) · [V5.3 renkli gölge ölçümleri](docs/o1-03-v53/README.md) · [V5.2 gölge ve yansıma sınamaları](docs/o1-03-v52/README.md) · [V5.1 referanslı deneyler](docs/o1-03/README.md) · [Kartta çalıştırma](KART.md) · [Deney kılavuzu](docs/v51.md) · [Test seti](test-seti/README.md)

## Problem ve kullanım senaryosu

### Bahrirota ve insansız deniz araçları

Bir insansız deniz aracı (İDA) görevdeyken kıyıdaki operatör sintineyi doğrudan göremez. Peki, araç su almaya başlarsa operatör bunu ne kadar erken fark edebilir?

**AQUA’yı hem Bahrirota’nın gelecekteki İDA projelerinde kullanmak hem de başka İDA ekiplerinin kendi araçlarına uyarlayabilmesi için geliştirdik.** Örneğin, AQUA’nın hesapladığı su seviyesi ve yükselme hızı aracın telemetri sistemine aktarılabilir. Böylece operatör, sürekli video bağlantısına ihtiyaç duymadan sintinedeki değişimi kıyıdan izleyebilir.

AQUA görüntüyü kart üzerinde işler. Panel ölçüm sonuçlarını isteğe bağlı olarak görüntü içermeyen bir JSONL dosyasına yazar. Sabit bir seviyeyi hızlı yükselişten ayırmak için geçmiş ölçümleri kullanır. Yükselme hızı kararsızsa geri sayımı durdurabilir. Su yüzeyi görünmediğinde seviyeyi sıfır kabul etmez.

### Diğer İDA ekipleri nasıl başlayabilir?

Kendi düzeneğinizde önce kameranın göreceği ölçüm alanını belirleyin ve görüntüdeki iki cetvel işaretini kullanarak ölçüm alanının yüksekliğini santimetre cinsinden belirleyin. Deney eşiğini kendi kabınıza göre ayarlayın. [Deney kılavuzundaki](docs/v51.md) adımlarla boş kapta ve kontrollü dolumda ölçümleri cetvelle karşılaştırabilirsiniz. Kaynak kodu, model dosyalarını ve [yapay test dizilerini](test-seti/README.md) bu denemeleri tekrarlayabilmeniz için paylaşıyoruz.

İlk deneyleri şeffaf bir kapta yaptık. Henüz bir İDA üzerinde telemetri entegrasyonu veya deniz denemesi yapmadık. Gerçek sintinede yağ, titreşim, tekne hareketi ve düşük ışığın ölçümlere etkisi ayrıca sınanmalı. Bu prototip pompayı kumanda etmez ve güvenlik alarmının yerini alamaz.

## Donanım düzeneği

![Sabit kamera, şeffaf kap, cetvel ve O1 işlem hattı](docs/duzenek.svg)

- Kart T3 Gemstone O1 Obsidian, TI AM67A. O1-03’e uzaktan erişildi.
- Sabit telefon kamerası, dıştan cetvel, düz yüzlü kap ve bazı deneylerde benekli arka plan kullanıldı. Cetvelin sıfırı iç tabanla hizalandı. Alan 0–15 cm, deney eşiği 12 cm. B1 dosyasının kamera kaydı Apple iPhone 15 Pro Max modelini gösteriyor.
- Telefon kayıtlarından bilgisayarda 160 × 192 RGB ölçüm alanı çıkarıldı. O1 önceden hazırlanmış kareleri işledi. Kamera doğrudan karta takılmadı. Panelde tarayıcı görüntü kaynağı ve görüntüleme aracıdır. Ağ, çizgi seçimi ve zaman takibi kartta çalışır.

## Kurulum ve çalıştırma

Referans ortam T3 Gemstone OS Minimal v2026.1, Ubuntu 22.04, Edge AI 11.0. NumPy ve TI ONNX Runtime kartın ortamından gelir. Model ve TIDL dosyaları bu klasördedir. Model indirme gerekmez.

Repo kökünden şablon denetimi ve resmî çevrimdışı değerlendirme çalıştırılır.

```bash
python3 -B olcum/kontrol.py --takim bahriyazilim
sudo python3 -B olcum/calistir.py --takim bahriyazilim
```

Yerel paneli veya CPU provasını takım klasöründen çalıştırabilirsiniz.

```bash
cd takimlar/bahriyazilim
source /opt/t3-edgeai-env
bash kart_kontrol.sh
AQUA_MOTOR=cpu bash degerlendir.sh
AQUA_MOTOR=cpu python3 -B src/server.py --port 8765 --uzak
```

Panel için [tünel ve bağlantı](KART.md) adımlarını izleyin. Mac’te ayrı bir yerel prova için Python 3.11 ile sanal ortam oluşturup `python3 -m pip install -r requirements-mac.txt` ve `python3 -B src/server.py --open` çalıştırın. **Yapay deney** düğmesi uygulamayı su kullanmadan gösterir.

| Başlangıç | Koşul | İşlev |
|---|---|---|
| Standart | Önceden alınmış referans yok | Optik filtre, CNN ve zamansal takip. Yarışma betiği bu yolu ölçer. |
| Boş kap · Hızlı başlangıç | Video dosyası, ilk saniye kuru ve sabit | İlk 10 kare 10 Hz, ardından 5 Hz. Benekli fonda sabit parlak şeridin örtülmesini kontrol eder. |
| Boş kap | İlk 5 saniye kuru ve sabit | Kuru görüntüye göre değişim ve ağ çıktısını birleştirir. |
| Benekli fon · Kısmen dolu | Su alt yarıda, üst desen sabit | İlk 10 karede desen referansı alır. Hareket başlayana kadar okuma gelmeyebilir. |

Panelin varsayılan motoru CPU’dur. Değerlendirmede otomatik seçim, uyumlu kartta TIDL8’i dener. Başarısız olursa tüm seti CPU’da yeniden işler ve nedeni kaydeder. Karşılaştırmada `AQUA_STRICT=1` ile bu dönüş kapatılır. [Komutlar ve çıktı dosyaları](KART.md).

Gerçek çekimde düzeneğe uygun **Boş kapla başlat** veya **Benekli fon · Kısmen dolu** seçeneğini kullanın. Ana ölçüm kesilirse panel güçlü bir görsel eşleşmeyi ≈ simgesiyle ayrıca gösterebilir. Bu değer alarm, hız ve kalan süre hesabına girmez.

## Model

**V5.6 yardımcı okuma** — [Kısa süreli çizgi eşleştirmesi](src/sureklilik.py) son doğrulanmış çizginin çevresindeki deseni yeni karede arar. O1-03’te beyaz fonlu dolumun ölçüme ayrılan 501 karesinin 441’inde ana ölçüm, 16’sında ek görsel okuma var. Görsel kapsama %88,0’dan %91,2’ye çıktı. Ek kareler bağımsız olarak etiketlenmedi. Kuru kayıtta iki yöntem de seviye vermedi. [Gerçek kayıtlar ve sınırlamalar](docs/o1-03-v56/README.md).

**V5.5 gölge kontrolü** — [Yeni yöntem](src/gecis.py) çizginin çevresindeki 47 satırda parlaklık ve renk değişiminin ne kadar hızlı tamamlandığını ölçer. Aynı 96 yapay gölge karesinde hatalı okuma TIDL8’de **20 → 0**, CPU’da **19 → 0** oldu. CPU’nun kaçırdığı 22. bulanık su karesi tekrar doğru ölçüldü. Bu grup geliştirmede kullanıldı. [Diğer testler ve sınırlamalar](docs/o1-03-v55/README.md).

**Önceki denetimler** — [V5.3](src/renk.py) renk değişiminin genişliğini ölçer. [V5.4](src/sinir.py) parlaklık ve yerel kontrastın birlikte zayıflamasını inceler. Sıcak ve soğuk gölgelerle ilgili sonuçlar [önceki raporda](docs/o1-03-v54/README.md) yer alıyor.

**V5.2 değişikliği** — Standart modda [optik filtre](src/optik.py) parlak bir şeridi komşu bölgelerle karşılaştırarak parlamayı azaltır. Ağın aday çizgilerinde iki taraftaki renk ve parlaklığın kalıcı biçimde değişip değişmediğini kontrol eder. Güvenilir bir sınır yoksa seviye vermekten kaçınır. Standart takipçi başlangıçta zayıf ya da yüksek görünen seviyeler için üç tutarlı gözlem ister. 5 Hz’de başlangıç gecikmesi yaklaşık 0,4 sn olabilir. Bu kontroller CPU’da çalışır. Ağın ağırlıkları, TIDL8 çıktıları ve referanslı iki deney modu korunmuştur.

- **Mimari** — [AQUA-Net](model/aquanet.onnx) 7.857 öğrenilebilir parametre içerir. On şeritte yakın ve uzak satırların RGB farkları 1 × 6 × 192 × 10 tensörüne çevrilir. Dört 3 × 3 evrişim ve ReLU ardından 1 × 1 evrişim konum puanları üretir.
- **Görev** — Su çizgisini konumlandırma, santimetreye dönüştürme ve eşik takibi. [Çizgi seçimi](src/algila.py) en az beş geçerli şerit arar. [Yüzey takibi](src/yuzey.py) ve [benekli referans](src/benek.py) ayrı deney modlarıdır.
- **Başarım metriği** — Görünür karelerde mutlak seviye hatası en çok 0,5 cm olanların oranı. Bu tolerans masaüstü cetvel deneyinde anlamlı bir farkı temsil eder. Okunamayan görünür kareler başarısız sayılır. Kapalı ve susuz görüntülerde hatalı ölçüm ile yanlış alarm ayrıca verilir.
- **Eğitim verisi** — Takımın ürettiği 1.500 yapay görüntü. Su çizgisi, eğim, bulanıklık, gölge, örtülme ve çizgisiz örnekler programla oluşturuldu. Satır hedefleri görüntü geometrisinden elde edildi. Hazır model veya haricî veri seti kullanılmadı.
- **Eğitim süreci** — CPU üzerinde PyTorch ile 18 dönem. Veri tohumu 371, ağırlık tohumu 37. Toplam eğitim süresi kaydedilmedi. [Günlük](docs/cnn-egitim.txt) ve [yeniden üretme adımları](docs/deney.md).
- **Biçim ve hızlandırıcı** — ONNX ve [TIDL8 çıktıları](model/tidl8/). AM67A için TI 11.0 araçları ve 40 yapay eğitim örneğiyle kalibrasyon yapıldı. [Derleyici](docs/derleme.txt) dokuz düğümün tamamını tek C7x alt grafiğine aktardı. Tensör oluşturma, çizgi uydurma, referans karşılaştırması, takip ve alarm CPU’da kalır. [CPU modeli](model/aquanet.onnx) aynı ağın kayan noktalı sürümüdür.
- **Test verisi** — [Yedi etiketli NPZ dizisi](test-seti/README.md), 5 Hz, 500 yapay kare. İlk dört dizi geliştirme sırasında görüldü. Üç ek dizi ağ sabitlendikten sonra üretildi. Eğitim ve kalibrasyonda bu set kullanılmadı. Optik filtre geliştirilirken bu yedi dizi incelendi. Orijinal videolar pakete dahil edilmedi. A3’ün anonim kısa kesiti ayrı bir geliştirme deneyi olarak çalışır ve ana puana katılmaz.

## Sonuçlar

Takımın KYS adı **bahriyazılım**, proje adı **Bahrirota AQUA**. Önceki kart ölçümlerinde kullanılan `bahrirota` klasör adı, orijinal ölçüm dosyalarında korunmuştur. Güncel çalıştırma komutları `bahriyazilim` klasörünü kullanır.

**O1-11 ölçümü** · [V6.0 deneyi ve V5.9 standart yolunun kart doğrulaması](docs/v6/README.md). Aşağıdaki tabloda eski sürümlere ait donanım ölçümleri yer alıyor. [V5.5 TIDL8 işlem süreleri](docs/o1-03-v55/sonuc.json) kare başına ön işlemde 6,06 ms, ağ ve sayaçta 1,78 ms, çizgi seçiminde 20,09 ms ve takipte 0,49 ms idi.

V5.6 paneli, V5.5 standart ölçüm kodunu ve ağı değiştirmedi. O1-03 üzerinde [yarışma betiği](../../olcum/calistir.py) ağ yalıtımıyla tamamlandı. [Durum](docs/o1-03-v55/durum.json) · [Sonuç](docs/o1-03-v55/sonuc.json) · [Motor kaydı](docs/o1-03-v55/ortam.json) · [CPU tekrarı](docs/o1-03-v55/cpu.json).

| Standart mod · aynı yapay kareler | V5.1 TIDL8 | V5.2 TIDL8 | V5.3 TIDL8 | V5.4 TIDL8 | V5.5 TIDL8 |
|---|---:|---:|---:| ---: | ---: |
| ±0,5 cm isabet | 370 / 430 | 430 / 430 | 430 / 430 | 430 / 430 | 430 / 430 |
| Yansıma dizisi isabeti | 0 / 60 | 60 / 60 | 60 / 60 | 60 / 60 | 60 / 60 |
| Kuru gölgede sahte ölçüm | 60 / 60 | 0 / 60 | 0 / 60 | 0 / 60 | 0 / 60 |
| Kapalı görüntüde sahte ölçüm | 0 / 10 | 0 / 10 | 0 / 10 | 0 / 10 | 0 / 10 |
| Geçiş öncesi uyarı | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |
| Yanlış alarm olayı | 1 | 0 | 0 | 0 | 0 |
| Donanımda doğrulanan çağrı | 500 / 500 | 500 / 500 | 500 / 500 | 500 / 500 | 500 / 500 |
| Ortalama / p95 gecikme | 7,55 / 8,58 ms | 10,45 / 11,01 ms | 12,79 / 13,70 ms | 15,08 / 17,52 ms | 28,46 / 60,53 ms |
| İşlem hızı | 132,45 kare/sn | 95,70 kare/sn | 78,19 kare/sn | 66,32 kare/sn | 35,14 kare/sn |

**Yorum** — 430/430, geliştirmede incelenmiş yedi yapay dizinin sonucudur. V5.5 CPU ortalaması 40,06 ms, TIDL8 ortalaması 28,46 ms. Bu sette iki motor aynı sayıda isabet verdi. TIDL8 ile ortalama işlem süresi CPU’ya göre yaklaşık %29 azaldı. Ağ hızlandırıcıda çalışırken optik hesaplar CPU’da kalır. Kamera, aktarım ve ekran süresi hariçtir.

**Süre sınırı** — 3.008 ek karede 200 ms’yi aşan işlem sayısı TIDL8’de 0, CPU’da 0. Bu süreye aktarım ve takip dahil değildir.

**Sınırlar** — Son ayarlarla aynı dağılımdan üretilen yeni 96 gölge karesinde TIDL8 hata sayısı 16 → 4 oldu. Üretici ve algoritma aynı eğri ailelerini kullanır. İki sınıf için ortak bulanıklık kullanılan farklı deneyde hata 12 → 12, su isabeti 33 → 33 oldu (her grupta 96 kare). Mac CPU’da gerçek kuru kapta 273 karede takip sonrası 5 hatalı seviye kaldı. Alarm oluşmadı. Gerçek dolumlarda standart mod seyrek ölçüm verdi. Düzeneğimiz için referanslı başlangıç öneriyoruz. [Ayrıntılar](docs/o1-03-v55/README.md).

**Referanslı deneyler · V5.1 arşivi.** Üç fiziksel dolum, bir kuru kontrol ve dolumlardan birinin kısa kurgusu kullanıldı. O1-03 üzerinde önceki üç turda 1.695 ölçüm/tur için CPU 31,32 ms, TIDL8 19,01 ms ortalama verdi. 30 dakikalık CPU testi bu önceki sürümde yapıldı. V5.5 kopyasıyla aynı beş kayıt Mac’te tekrar işlendi. 1.695 zaman, seviye, durum ve tahmin satırı önceki kart CPU izleriyle eşleşti. Bu modlar bağımsız referans yöntemlerini kullanır. Yeni optik filtreye ait gerçek ortam ölçümü olarak sayılamaz. [Ayrıntılar](docs/o1-03/README.md).

## Demo videosu

[O1-11 üzerinde su seviyesi ve ortam takibi · V7.5](https://youtu.be/oW19TDy5qk4)

O1-11, önceden kaydedilmiş A3K dolumunu TIDL8 ile saniyede 5 kare hızında işlerken kartın HDC2010 sensöründen canlı sıcaklık ve nem verisi aldı. Fiziksel cetvel görünümünü aynı dolumun eşzamanlı karelerinden görsel karşılaştırma için sonradan ekledik. Model yalnızca kabın içini gördü.

Kaynak videoda **41,6 sn** işaretinde ilk ön uyarı geldi. **50,4 sn** işaretinde kart 12 cm eşiğini bildirdi ve sanal pompa devreye girdi. İki bildirim arasındaki süre **8,8 saniye**. Tekne ve pompa sanaldır. A3K, geliştirmede kullanılan tek bir kontrollü dolumdur.

[Gerçek dolumun cetvel etiketleri](test-seti/gercek/cetvel.json) · [Ayrı 10 dakikalık sıcaklık deneyi](docs/v75/README.md)

## Bu yarışmadaki katkı

AQUA bu yarışma için geliştirildi. Takım sentetik veri üreticisini, AQUA-Net modelini, referanslı seviye takibini, paneli ve ölçüm araçlarını hazırladı. ONNX ağı O1’e taşındı ve TIDL8 için derlendi. Ortam tahmininin [eğitim ve doğrulama dizilerini](training/iklim7/) yeni [O1 ölçümlerinden](docs/v73/sensor.jsonl) ayrı sunuyoruz.

## Kullanılan yapay zekâ araçları

OpenAI Codex kod, eğitim, derleme, test, ölçüm, görselleştirme ve dokümantasyon hazırlığında kullanıldı. Claude teknik incelemeleri satır düzeltmesi, telemetri, karşı testler ve ölçüm betiklerine katkı sağladı. Deneyler yerel CPU üzerinde tekrarlandı.

## Takım ve lisans

- **Takım** bahriyazılım
- **Takım Kaptanı** [@ysfaymz](https://github.com/ysfaymz)
- **Üyeler** [@batuhanmuyltlu-prog](https://github.com/batuhanmuyltlu-prog), [@fratyaldiz](https://github.com/fratyaldiz), [@MCD-33](https://github.com/MCD-33), [@nckra](https://github.com/nckra)
- **Danışman** Yok
- **Lisans** Takım çalışmaları ve yapay veriler referans deponun [MIT lisansı](LICENSE) kapsamındadır.
- **Üçüncü taraflar** [NumPy](https://github.com/numpy/numpy) ve [PyTorch](https://github.com/pytorch/pytorch) BSD türü lisanslar, [ONNX](https://github.com/onnx/onnx) Apache-2.0, [ONNX Runtime](https://github.com/microsoft/onnxruntime) MIT. TI Edge AI derleyicisi ve çalışma zamanı TI koşullarına tabidir ve pakette dağıtılmaz. [FFmpeg](https://ffmpeg.org/legal.html) kayıt hazırlamada haricî araçtır. Lisansı derlemeye bağlı olarak LGPL veya GPL’dir.
