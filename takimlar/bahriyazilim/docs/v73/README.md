# AQUA V7.3 · Kamera donduğunda ne oluyor?

19 Aralık 2026 · T3 Gemstone O1-11 · ARM64 · Python 3.10.12 · TI ONNX Runtime 1.15

İDA panelindeki tekne, su, pompa ve fan sanaldır. Ayrı bir deneyde kartın HDC2010 sensörünü canlı okurken tek bir gerçek dolum kaydını işledik. Bu iki veri kaynağı farklı zamanlara ve ortamlara aittir. Fiziksel bir pompaya komut göndermiyoruz.

## İki dakikada paneli deneyin

Takım klasöründe [yerel bağımlılıkları](../../requirements-mac.txt) kurup `python3 -B src/server.py --open --ida` çalıştırın. Ortam verisi olarak **Simülasyon** seçin. Ayar değişince deney baştan başlar. **Verileri indir** o ana kadarki zaman serisini JSON olarak kaydeder.

1. **Ani su baskını** ve **Kapalı çevrim** ile başlayın. Tahliye hızını önce 0, sonra 1 cm/sn yapın. Yaklaşık 15. saniyeden sonra tepe seviyelerini karşılaştırın. Sıfır kapasitede kontrolcü pompayı çalıştırsa bile tahliye gerçekleşmez.
2. **Donma · Dolum sürüyor** ile **Donma · Dolum duruyor** deneylerini karşılaştırın. Görüntü 10. saniyede sabitlenir. İki saniye sonra sistem ölçümü geçersiz sayar. Gerçek seviye yerine koşullu bir uyarı gösterir. Su akışının durduğunu o sırada görüntüden öğrenemez.
3. **Sensör kopması** deneyinde 20–35. saniyeler arasında ortam ölçümü ve fan kararı askıya alınır. Dönüşte geçmiş sıfırlanır ve yeni tahmin için 10 ölçüm beklenir. **Doyuma yakın hava** deneyinde bağıl nemi ve çiy noktası farkını izleyin.

## Su deneyi

Sanal tankın kesiti 200/3 cm², başlangıç seviyesi 3,20 cm. Ani baskında 3. saniyeden sonra giriş 0,81 cm/sn. Denetleyici yalnız görüntüden elde edilen ölçümü kullanır. Doğrulanmış 12 cm alarmında pompa başlar, 11 cm veya altında durur. Geçersiz görüntüde askıya alınır. Bir sonraki karede seviyeye (giriş − etkin tahliye) × 0,2 sn eklenir. 1 cm/sn bu tankta 4 L/dk eder. Laboratuvar modeli dalga içindeki akışkan dinamiğini veya fiziksel pompa karakteristiğini doğrulamaz.

**Üst sınır 15,50 cm.** Bu değere ulaşıldığında simülatör daha yüksek seviyeleri gösteremez. Önceki açık çevrim örneği 14 cm'de sınırlandığı için pompa etkisini aşağıdaki aynı tank deneyinden hesaplıyoruz. Her satır 200 yapay kare, 40 saniye, 5 Hz. Sadece kapasite değişiyor. Aynı başlangıç ve giriş altında [CPU](debi-cpu.json) ve [TIDL8](debi-tidl8.json) sonuçları verilmiştir.

| Tahliye (cm/sn) | Tepe CPU (cm) | Tepe TIDL8 (cm) | TIDL8 pompa komutu (sn) |
|---:|---:|---:|---:|
| 0 | 15,500 (sınır) | 15,500 (sınır) | 25,8 |
| 0,4 | 15,500 (sınır) | 15,500 (sınır) | 25,8 |
| 1,0 | 12,272 | 12,272 | 21,0 |
| 1,6 | 12,312 | 12,338 | 13,4 |

1,0 cm/sn ayarı iki motorda da en düşük tepeyi verdi. 1,6 cm/sn ile pompanın komut aldığı süre kısaldı, ancak tepe biraz yükseldi. Örnekleme ve tekrar devreye girme zamanları sonucu etkileyebilir. Tek koşudan genel bir optimum çıkarmıyoruz.

### Donma, veri kaybı ve süreler

[CPU günlüğü](lab-cpu.json) · [TIDL8 günlüğü](lab-tidl8.json) · [Deney kodu](../../training/lab73.py)

| Yapay deney | TIDL8 okuma / 200 | Tepe (cm) | İlk alarm (sn) | İşlem p50 CPU / TIDL8 (ms) |
|---|---:|---:|---:|---:|
| Ani baskın, açık çevrim | 200 | 14,00 | 14,2 | 31,52 / 18,57 |
| Ani baskın, kapalı çevrim | 200 | 12,27 | 14,2 | 31,48 / 19,07 |
| Donma, dolum sürüyor | 158 | 15,50 | 20,4 | 30,79 / 18,49 |
| Donma, dolum duruyor | 160 | 8,87 | — | 31,16 / 18,97 |
| Sensör kopması | 200 | 3,20 | — | 31,88 / 20,53 |
| Doyuma yakın hava | 200 | 3,20 | — | 32,35 / 19,75 |
| Kamera kesintisi | 135 | 3,20 | — | 30,90 / 18,68 |
| Çoklu risk | 200 | 12,22 | 19,8 | 31,63 / 19,49 |

**Kritik sınır** her iki donma deneyinde de 12. saniyede aynı koşullu uyarı geldi. Akış sürdüğünde 14. saniyede eşik geçildi. Ölçüme dayalı alarm 20,4. saniyede, yani 6,4 sn geç geldi. Tank bu sırada üst sınırına ulaştı. Akış durduğunda pompa hiç çalışmadı. İki motordaki toplam 3.200 senaryo adımında geçersiz okuma sırasında pompa çalıştırılmadı, eksik giriş olağan sayılmadı ve görüntü hazırlama dahil 200 ms aşılmadı. Donmanın tanınmasına kadar geçen ilk 2 sn bu kontrolün dışında kalır.

Kamera donduğunda tekrar eden kareler geriye dönük olarak eğim hesabından çıkarılır. Son 3 sn içinde en az 8 ölçüm ve 1,5 sn geçmiş gerekir. Nokta çiftlerinden hesaplanan ortanca hız en az 0,05 cm/sn olmalı, ortanca artık en fazla 0,25 cm olmalı. Önümüzdeki 10 sn içinde eşik öngörülürse son ölçümden en fazla 10 sn boyunca koşullu bilgi verilir. Bu bilgi ölçüm, kesin alarm veya pompa komutu üretmez. Fiziksel kameranın bağlantısı tamamen kesilirse tarayıcı ölçümü durdurur.

Süreler sanal zaman beklenmeden alınır. JSON'daki `render_ms` yapay görüntü hazırlama, `processing_ms` kalan işlem süresidir. Her üçlü sırasıyla ortanca, yüzde 95 ve maksimum süreyi verir. Tarayıcı çizimi ve ağ gecikmesi dahil değildir. `loss_s` ilk geçersiz kareyi, `delay_s` ilk alarm zamanı ile örneklenen ilk gerçek eşik geçişi arasındaki farkı gösterir. Eşik geçilmezse gecikme boş kalır.

## Canlı sıcaklık ve nem

[180 ölçüm](sensor.jsonl) · [Tahminler ve olay eşleşmesi](sensor.json) · [Belirsizlik hesabı](stats.json)

Bir saniye arayla alınan 180 ölçümde sıcaklık 35,37–35,71 °C, bağıl nem %18,51–20,60 aralığındaydı. İlk 10 örnekten sonra 30 sn ilerisi için 141 hedef değerlendirildi. 104. saniyede verilen ısınma uyarısını 105. saniyede algoritmanın belirlediği bir sıcaklık artışı izledi. Bağımsız arıza etiketi yoktur.

| Ölçüt | Sıcaklık (°C) | Bağıl nem (yüzde puan) |
|---|---:|---:|
| Son ölçümü koruma, MAE | 0,09607 | 0,22609 |
| Panelde kullanılan V7.2 tahmini, MAE | 0,08903 | 0,18037 |
| Tahmin eksi son ölçüm, MAE farkı | −0,00704 | −0,04572 |
| Fark için yaklaşık %95 aralık | −0,02121 … +0,00838 | −0,09022 … +0,01346 |

Tek oturumda sıcaklık hatası %7,3, nem hatası %20,2 daha düşük. İki aralık da sıfırı içeriyor. [Önceki eşzamanlı deneyde](../v72/README.md) nem hatası artmıştı. Bu sonuçlardan genel üstünlük çıkaramayız. Aynı hedeflerin hatalarını eşleyerek 30 örneklik hareketli bloklarla 2.000 tekrar yaptık. [Betik](../../training/istatistik73.py) 120 hedeften az veri olduğunda aralık hesaplamaz. Bu kısa seride aralıklar betimseldir.

[Eğitim örnekleri](../../training/iklim7/egitim.csv) 36,7546–37,0542 °C ve %16,7358–17,6468 bağıl nem aralığında. **180 ölçümün tamamı eğitim aralığının dışındaydı.** Panel her değişken için bu sınırları kontrol eder. Doğrulama ve kalibrasyon örnekleri sınırları genişletmez. Uyarı, hangi verilerin modele yabancı olabileceğini gösterir. Aralık içinde kalmak tek başına doğruluğu garanti etmez.

[Çiy noktası hesabı](../../src/deney73.py) sıvı su için [Sensirion'un Magnus bağıntısını](https://irtfweb.ifa.hawaii.edu/~tcs3/tcs3/Misc/Dewpoint_Calculation_Humidity_Sensor_E.pdf#page=1) kullanır. Hava ile çiy noktası arasındaki fark en fazla 2 °C ise panel doyuma yakınlık bildirir. Bu, deney için seçilmiş bir sınırdır. Yüzey sıcaklığını ölçmediğimiz için yoğuşma olduğunu söyleyemeyiz.

## Kartta iki ayrı su testi

- **Standart AQUA-Net.** [Resmî betik](durum.json) [500 yapay karede](sonuc.json) 35,00 FPS ölçtü. Görünür 430 karenin tamamı ±0,5 cm içinde, MAE 0,0812 cm. 60 susuz ve 10 örtülü karede okuma yok. Sayaç 500 TIDL8 çağrısı ve sıfır CPU yedeği gösterdi. [Ortam dosyasındaki](ortam.json) V5.9 etiketi standart su çekirdeğine ait. Geçici kart klasöründe Git geçmişi ve son teslim listesi olmadığı için bu iki alan boş.
- **Kuru referanslı çift görüntü ağı.** [A3K kaydını](a3k.json) 5 Hz ile oynatırken [71 canlı HDC2010 örneği](a3k.jsonl) aldık. 349 karede 330 okuma, 42 etiketin 42’sinde ±0,5 cm içinde sonuç, 0,1135 cm MAE, ortanca 33,35 ms işlem süresi ve sıfır geç kare ölçtük. İlk ön uyarı 41,6 sn, ilk doğrulanmış eşik bildirimi 50,4 sn. Bu fark iki yazılım çıktısı arasındadır. A3K geliştirmede de kullanıldı. Tek çekim, bağımsız saha doğruluğunu veya canlı kamera başarısını göstermez.

## Tekrar ve denetim

Takım dizininde Python 3.11 ile aşağıdaki komutları çalıştırın.

```bash
shasum -a 256 -c dosyalar.sha256
python3 -B training/kanit73.py
python3 -B -m unittest discover -s tests
```

[Doğrulama betiği](../../training/kanit73.py) [girdileri](girdi.sha256) denetler, A3K ve simülasyonları CPU üzerinde tekrarlayıp kart kayıtlarıyla karşılaştırır. Sensör tahminlerini ve istatistikleri yeniden hesaplar. Kayıtlı TIDL8 sonuçlarında tutarlılık denetimi yapar. Gerçek hızlandırıcı ölçümü için [kart ortamı](../../KART.md) gerekir. V7.2 dosya listesi tarihsel kayıttır. Önceki kanıtları mevcut kaynakla çalıştırırken V7.3 girdi listesi kullanılır.

O1 üzerinde takım dizininde boş çıktı adlarıyla çalıştırın. CPU ve TIDL8 deneyleri sırayla yapılır.

```bash
source /opt/t3-edgeai-env
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B training/sensor72.py --kaydet yeni.jsonl
python3 -B training/istatistik73.py yeni.jsonl
python3 -B training/lab73.py --motor cpu --out lab-cpu.json
python3 -B training/debi73.py --motor cpu --out debi-cpu.json
sudo bash -c 'source /opt/t3-edgeai-env && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 && python3 -B training/lab73.py --motor tidl8 --out lab-tidl8.json && python3 -B training/debi73.py --motor tidl8 --out debi-tidl8.json'
sudo bash -c 'source /opt/t3-edgeai-env && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B training/o1_eszamanli.py --su tidl8 --ortam hdc --tur 1 --out yeni-a3k.json'
```

Resmî betik için depo kökünde `sudo python3 -B olcum/calistir.py --takim bahriyazilim --cikti "$PWD/resmi"` çalıştırılır. Yeni canlı sensör ölçümleri ortam ve kart yüküyle değişir.
