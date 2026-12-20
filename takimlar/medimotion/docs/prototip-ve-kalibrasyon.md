# İlk prototip ve IMU kalibrasyonu

Bu not sentetik yama deneyi ve sensör ölçümlerini belgeler. Güncel YOLOX için [takım README’sine](../README.md) bakın.

### Kalibrasyon ve sürüş kaydı

İvmeölçeri kalibre etmek için kartın her ekseni boyunca iki zıt sabit konumda toplam altı CSV alın. Bu kayıtları kalibrasyon uygulanmadan alın. `imu_kalibrasyon.py` statik örneklerin yerçekimi vektöründen konumlarını ayırt eder. Her eksen için zıt yönlerin ortasından ofseti, aralarındaki farktan ölçeği hesaplar. Jiroskop için altı sabit kaydın ortalaması sıfır ofseti olarak kullanılır. Yedinci, ayrı bir sabit kayıtla kontrol yapılır. Bu yöntem jiroskop ölçeğini ve eksenler arası etkileşimleri ölçmez.

```bash
python3 src/imu_kalibrasyon.py hesapla kalibrasyon.json konum-{1,2,3,4,5,6}.csv
python3 src/imu_kalibrasyon.py dogrula ayri-kontrol.csv kalibrasyon.json

surus="$HOME/medimotion-kayit/surus-001"
mkdir -p "$surus"
cp -n kalibrasyon.json "$surus/kalibrasyon.json"
python3 src/imu_kaydet.py "$surus/imu.csv" --seconds 900 \
  --calibration "$surus/kalibrasyon.json" --live
```

Her fiziksel kart için kendi kalibrasyon dosyasını kullanın. CSV'nin fiziksel birim sütunları kalibrasyonla düzeltilir. Ham sayım sütunları kalibrasyon öncesi değerleri saklar. Betik kapanışta örnekleme hızını, en uzun boşluğu ve doyum sınırına ulaşan satır sayısını bildirir.

Kartı araçta oynamayacak biçimde sabitleyin. Aracın ileri, sağ ve yukarı yönlerinin kart eksenleriyle eşlemesini o sürüşün notlarına yazın. Önce araç dururken kısa bir ön kayıt alın. Ardından yolculuğu ayrı bir dosyaya kaydedin. Olay zamanlarını bir yolcu, kayıt başlangıcına göre saniye cinsinden not edebilir. Etiket dosyasında `baslangic_s,bitis_s,etiket` sütunlarını kullanın. Normal kullanımda gerçekleşen olayları etiketleyin. Belirsiz zaman aralıklarını eğitim dışında bırakın.

Referans ortam şartnamede Ubuntu 22.04 ve `t3-gem-o1-edgeai` 11.0 olarak belirtiliyor. Fiziksel test kartı Ubuntu 24.04, Python 3.12.3, `t3-gem-o1-edgeai 11.0-3~ubuntu24.04` ve `t3-edgeai-firmware 11.0.1` kullanıyor. Ubuntu 22.04 referans ortamında da test gerekiyor.

## Model

Görüntü prototipi 32 × 32 gri tonlu bir yol bölgesini normal, çukur veya kasis olarak sınıflandırır. Dört sabit kontrast filtresinin ardından ReLU, ortalama havuzlama ve öğrenilmiş doğrusal sınıflandırıcı gelir. Eğitim betiği 600 yapay yama üretir. Model yalnızca sentetik şekiller üzerinde geliştirilmiştir. Kamera entegrasyonu ve gerçek yol görüntülerinde eğitim bekliyor.

O1, her karenin çekim zamanını ve model tahminini son üç saniyelik bellekte izler. Hız örnekleri arasındaki hareketi sabit hızla yaklaşık hesaplar. Dikey ivmenin büyüklüğü 1 g'den en az 2 m/s² saptığında aracı yaklaşık 8 metre önce görüntüleyen tahmini arar. Kabul aralığı ±1,5 metre, asgari sınıf skoru 0,70 ve yeniden tetikleme süresi 400 ms'dir. Eşleşme yoksa olay darbe olarak kalır. Yatay ivme ve dönüş hızının birlikte artışı manevra olarak işaretlenir. Bu sezgisel eşikler, hız ve bakış mesafesi sentetik senaryoya aittir. Gerçek kullanım için kamera geometrisi, hız kaynağı ve ortak zaman tabanı doğrulanmalıdır.

### Sentetik senaryoyu çalıştırma

Takım dizininde Python 3.10 veya üstüyle çalıştırın. Veri üretimi yeni bir dizin ister. Hazır örnek paketindeki `senaryo/` dizini için doğrudan ikinci komut kullanılabilir.

```bash
python3 training/sentetik.py senaryo
python3 src/fuzyon.py senaryo --motor referans
```

`imu.csv` 100 Hz'de altı ekseni, `kareler.csv` 10 Hz'de hız ve kare zamanlarını içerir. Her iki akışın zamanı aynı başlangıçtan nanosaniye cinsindendir. `yol.gray` satır sırasıyla her kare için 1024 adet işaretsiz bayt saklar. Python referans uygulaması `model/sentetik.json` ağırlıklarını CPU'da çalıştırır. Eğitim ve bilgisayardaki ONNX doğrulaması için denenmiş sürümler NumPy 1.26.4, ONNX 1.17.0 ve ONNX Runtime 1.20.1'dir.

```bash
python3 training/egit.py
python3 src/fuzyon.py senaryo --motor onnx
```

### TIDL doğrulaması

Derleme için x86 Linux'ta [TI EdgeAI TIDL Tools](https://github.com/TexasInstruments/edgeai-tidl-tools/tree/11_00_06_00) ortamını hedef SDK ile eşleştirin. SOC=am67a ile TI ortamını yükledikten sonra takım dizininde `python3 training/tidl_derle.py artifacts` çalıştırın. Betik INT8 kalibrasyonu için farklı bir tohumla 30 görüntü oluşturur. Derlenmiş dizini ve aynı ONNX dosyasını O1'e taşıyın. [Referans ortam](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/getting-started) etkin bir kartta, takım dizininden çalıştırın.

```bash
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/fuzyon.py senaryo --motor tidl --artifacts artifacts'
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/tidl_test.py senaryo artifacts yeni-rapor.json'
```

TIDL modunda sağlayıcı ve her çıkarım için TI alt grafiği işlem zamanları kontrol edilir. AM67A için derlenen ağ, 4×4 ortalama havuzlamayı art arda iki 2×2 işlemle uygular. Tek alt grafikte altı ONNX düğümünün tamamı TIDL üzerinde çalıştı. Giriş hazırlığı, hız entegrasyonu, sınıf skorları ve IMU kararları CPU'da hesaplanır. Hazır paket `artifacts/` ve `senaryo/` içerir. Yeniden derlerken yeni bir çıktı dizini kullanın ve derlenmiş dosyaları karşılık gelen ONNX modeliyle birlikte saklayın.

Gerçek başarım için eğitim ve test ayrı sürüşlerden oluşturulacak. Sınıfların eşit ağırlıkla değerlendirilmesi için Macro F1 kullanılacak. Sentetik veriler `test-seti/` dışında tutulur.

## Sonuçlar

Fiziksel O1 üzerinde 180 sentetik karenin tamamında TI alt grafiği süresi ölçüldü. Aynı 174 karede CPU ve INT8 aynı sınıfı seçti. Kalan 6 karede CPU normal, TIDL çukur tahmini verdi. Bu altı skor 0,40–0,46 aralığında kaldığı için 0,70 karar eşiğini geçmedi. İki çalışma dört olayın tür ve zamanlarında eşleşti.

| O1 üzerinde tek kare | Medyan | p95 |
|---|---:|---:|
| ONNX Runtime CPU | 0,399 ms | 0,562 ms |
| TIDL INT8 | 1,362 ms | 1,482 ms |

Ölçüm, kayıtlı 32×32 yamayı tensöre dönüştürme ve model çağrısını, TIDL tarafında ayrıca çalışma zamanlarını okuma kontrolünü kapsar. Kamera, dosya okuma ve IMU kararları ölçümün dışındadır. Bu küçük modelde CPU daha hızlı çalıştı. Gerçek yol görüntülerindeki doğruluk ve uçtan uca kamera gecikmesi henüz ölçülmedi.

18 saniyelik sentetik senaryoda 180 kare ve 1.800 IMU örneği işlendi. O1 CPU referansı ile bilgisayarın ONNX çıktısı aynı olayları verdi. 2,97 s'de çukur, 5,46 s'de kasis, 10,98 s'de görüntü eşleşmesi olmayan darbe ve 13,00 s'de manevra. Darbesiz iki görsel aday yol olayı üretmedi. Bu sonuç yazılımın işlev kontrolüdür.

Altı konumlu kalibrasyondan ayrı alınan eğik kontrol kaydında, ortalama ivme vektörünün norm hatası 0,0461 m/s²'den 0,0048 m/s²'ye düştü. Ortalama jiroskop vektörünün normu 0,890 °/s'den 0,035 °/s'ye düştü. O1 üzerinde kalibrasyon açıkken alınan ayrı deneme 619 örnek, 103,06 Hz ve sıfır doyumlu satır verdi.

İlk fiziksel kart denemesinde sensör kimliği 0xEA olarak doğrulandı. Beş saniyede 515 örnek ve 102,94 Hz ölçüldü. 60 saniyelik masaüstü kaydında 6.176 örnek, 102,93 Hz, 9,88 ms p95 örnek aralığı ve 10,98 ms en uzun örnek aralığı ölçüldü. Ortalama ivme normu 9,874 m/s², ortalama jiroskop Y değeri +0,868 °/s oldu. Ham kanallarda doyum görülmedi. Bu kontrol, altı konumlu ivme ve bilinen açısal hızla jiroskop kalibrasyonunun yerini tutmaz. Gerçek sürüş sınıflandırma sonucu henüz yoktur.
