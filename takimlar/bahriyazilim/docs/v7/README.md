# İDA üzerinde ortam ve sintine takibi

## İki giriş, ayrı ölçümler

- **3D İDA** seçeneği tarayıcıda döndürülebilen bir gövde kesitini gösterir. Su simülasyonunda her 0,2 saniyelik adım için 160 × 192 RGB görüntü üretilir. AQUA-Net yalnız pikselleri alır. Modelin ölçtüğü seviye kesite yansır. Dalgalı denizdeki gövde hareketi temsili, eğim görüntü düzlemindedir. Sekiz senaryo, fiziksel araç veya deniz deneyi yerine geçmez.
- **Kamera ve video** ekranı mevcut ölçüm alanı seçimini ve başlangıç referansını korur. Sunucuyu canlı sensörle başlatırsanız ölçüm sırasında ortam satırı da çıkar. Önceden çekilmiş su ile o anda ölçülen hava aynı olayın kanıtı olarak kullanılamaz.
- **HDC2010** kartın çevresindeki sıcaklık ve bağıl nemi saniyede bir okur. İşlemci sıcaklığı, batarya, motor, duman veya su girişi hakkında doğrudan sonuç vermez. Sensör olmadan canlı mod açılmaz. Okuma hata verirse değer temizlenir. Geçmişte 1,5 saniyeyi aşan boşluk olduğunda tahmin geçmişi sıfırlanır. Simülasyonu duraklatmak canlı sensörün saatini durdurmaz.
- **Ortam kaydı** önceki 600 örnekli O1 ölçümünü oynatır. Ortamı simülasyona geçirirseniz seçilen senaryo sıcaklık ve nemi de belirler. Kayıtta veya canlı sensörde senaryolar bu verileri değiştirmez. Süre simülasyon adımlarını gösterir. Tarayıcı yavaşladığında akış gerçek zamandan geride kalabilir.

## Komutlar

Takım dizininde NumPy ve ONNX Runtime ile çalıştırın. Mac için [ana kurulum](../../README.md), kart için [bağlantı adımları](../../KART.md) geçerlidir. Görüntü ve ortam çıkarımı Python sunucusunun çalıştığı cihazda yapılır. Tarayıcı 3D çizimi yapar. Harici ağ kaynağı yoktur.

```bash
python3 -B src/server.py --ida --open
python3 -B training/iklim_tekrar.py
python3 -B training/ida_sina.py --seconds 600 --out tekrar.jsonl
```

Kartta Edge AI ortamı açıkken, her komutu ayrı çalıştırın. Sunucuyu SSH tünelinden /ida yolunda açın. İkinci komut 120 saniyelik canlı sensör koşusu yapar ve yapay su görüntüsünü aynı anda işler. Her koşu için yeni çıktı adı seçin.

```bash
AQUA_MOTOR=cpu python3 -B src/server.py --hdc --ida --port 8765 --uzak
python3 -B training/ida_sina.py --hdc --engine cpu --seconds 120 --out o1.jsonl
```

## Karar kuralları

Sanal pompa doğrulanmış 12 cm ölçümünde devreye girer ve 11 cm seviyesinde durur. Su kaybında askıya geçer. Sanal fan 42 °C ölçümünde başlar, 40 °C ve altında durur. Fan ve pompa akışı görselleştirir, girişleri değiştirmez. Bağıl nem %80'e ulaştığında veya 30 saniyede en az 10 yüzde puan yükseldiğinde panel bunu belirtir. İki farklı gösterge birlikte uyarı verdiğinde çoklu risk gösterilir. Kayıp bir kanal diğerindeki eşik uyarısını gizlemez. Deney eşikleri gerçek araçta kullanılmak üzere kalibre edilmedi. GPIO sürülmez.

## Ortam modelinin sınırları

Bir saniyelik tahmin Ridge kullanır. On örnekten sonra 30 ve 60 saniyelik tahminler başlar. Sıcaklık için LSTM ve Ridge seçildi. Bağıl nem için ONNX CPU üzerinde 1D-CNN çalışır. Evre eşleme ile olay örnekleri sıcaklık tahminini düzeltir. Model hızlı yapay değişimlerde geriden gelebilir. Panel iki kanalda da gerçekleşen 30 saniye hatasını aynı hedeflerde son değeri koruma yöntemiyle kıyaslar. Karşılaştırma betiği dört ondalıklı çıktıları, panel kendi içinde tam duyarlıklı değerleri kullanır.

[O1-11 web terminali](o1-ham.txt) ile 1 Hz hızda 120 çift ham değer toplandı. Kaynak CRC32 1505530594, en büyük örnekleme başlangıç gecikmesi 1,1 ms. [Tekrar betiği](../../training/iklim_tekrar.py) bütünlüğü kontrol eder ve IIO ölçeklerini uygular. [Sonuçlar](ortam.json) yerel CPU tekrarına aittir. Hata azaldıkça sonuç iyileşir.

| Ortam | 30 sn hedefi | Sıcaklık MAE / son değer (°C) | Nem MAE / son değer (yüzde puan) |
|---|---:|---:|---:|
| O1-11 kısa seri | 81 | 0,0486 / 0,0448 | 0,4550 / 0,3991 |
| Önceki O1 kaydı | 561 | 0,0391 / 0,0595 | 0,0498 / 0,0512 |

Kısa seride son değer her iki kanalda da daha başarılı. Örtüşen zaman pencereleri bağımsız deneyler sayılmaz. [Eski kayıt](oda.csv) önceki model çalışmalarında incelendi. Bu deneyler tekne ortamında doğruluğu kanıtlamaz.

## Yeniden eğitim

[Ortam eğitimi](../../training/iklim7) kendi O1 ölçümlerimizi kullanır. egitim.csv kısa model ve ağ eğitimini, dogrulama.csv seçim adımını, kalibrasyon420.csv çevrim profilini destekler. Örnek bankası bu üç kaydı kullanır. Aşağıdaki çıktı klasörü boş olmalı. ONNX dışa aktarımı için ayrıca onnx 1.17 gerekir. Dışa aktarım paketli ufuk.json modelini okur.

```bash
mkdir yeniden
python3 training/iklim7/egit.py training/iklim7/egitim.csv yeniden/iklim.json
python3 training/iklim7/evre_egit.py yeniden/evre.json
python3 training/iklim7/dongu_egit.py yeniden/dongu.json
python3 training/iklim7/uzun_egit.py yeniden/ufuk.json
python3 training/iklim7/onnx_kontrol.py yeniden/cnn-dense.onnx
```

## O1-11 üzerinde eşzamanlı CPU deneyi · 19 Aralık 2026

[Koşu özeti](o1-cpu.json) ikinci ve ayrı bir 120 saniyelik çalışmadır. `a14d81f` sürümünün dosya özetleri kartta doğrulandı. NumPy 1.26.4, TI ONNX Runtime 1.15.0 ve Edge AI 11.0 kullanıldı. İki model CPU üzerinde çalıştı. V6 hızlandırıcı sonuçları bu deney için geçerli değildir.

- Canlı HDC2010 üzerinde 120 ölçüm alındı. Kart çevresinde 35,1433–35,5889 °C ve %18,3670–19,2505 bağıl nem gözlendi. Sanal fan hiç çalışmadı.
- Aynı anda yapay su dizisinde 600 karenin tümünde ölçüm üretildi. Bu sayı kapsama oranını gösterir. Sanal pompa 501 karede açıktı.
- Ortanca, 95. yüzdelik ve en uzun işlem sırasıyla 59,13 ms, 86,18 ms, 106,92 ms. 200 ms üzerinde işlem yok. Bu süre görüntü üretimi, ölçüm ve karar aşamalarını kapsar. Tarayıcı çizimi, aktarım ve dosyaya yazma hariçtir.
- 30 saniyelik 81 hedefte ortalama mutlak hata sıcaklıkta 0,1571 °C, nemde 0,2927 yüzde puan. Son değeri korumak sırasıyla 0,1406 °C ve 0,2562 yüzde puan hata verdi. Bu oturumda model iki kanalda da geride kaldı. Tahminler yalnızca operatör bilgisi içindir.
- Ayrıca kartta panel sunucusunun canlı sensör modunda 11. ölçümde sıcaklık ve nem tahminlerini döndürdüğü denetlendi. Karttaki geçici kopyalar temizlendi. Bu ikinci koşunun yalnızca terminal özetini sakladık. İlk koşunun ham değerleri yukarıda yer alır.
