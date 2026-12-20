# STABIL V1.6 kararının zamanında teslimi

[Uygulama katmanı](../../../src/guard16.py) dondurulmuş [V1.6 kararını](../../../src/stop16.py) çağırır. Cihaz saatinde geç kalan bir öneriyi, ikinci isteğin önceki isteği duraklatmasını ve çıkarım arızasından sonra yanlış geri bildirim alınmasını önler. Yarışma komutu, model, karar eşiği ve eski değerlendirmeler aynen korunur. Bu katman isteğe bağlıdır ve tek başına cihaz çalıştırmaz.

## Nasıl kullanılır?

Tek bir üretici, kapanan **her** jiroskop bloğunu sıra numarasıyla gönderir. `end_ns` o bloğun son örneğinin alındığı anda, aynı cihazda `time.monotonic_ns()` ile kaydedilir. Kuyruktan çıkarırken yeni zaman damgası vermek gecikmeyi gizler. `seq` fiziksel blok sayacıdır. Kayıp bloklar olduğunda sayacı sıkıştırmayın. Açılışta model ve bütünlük hatalarının açıkça görülmesi için ilk yükleme hatası çağırana iletilir.

```python
import time
import numpy as np
from src.guard16 import GuardedPlanner

planner = GuardedPlanner()

def on_block(seq, end_ns, gyro_deg_s, new_request=None):
    # Aynı tamamlanmış blok. Satırlar örnek, sütunlar x, y, z.
    samples = np.asarray(gyro_deg_s, dtype=float)
    avg = samples.mean(axis=0)
    rms = float(np.sqrt(np.mean(np.sum(samples * samples, axis=1))))
    event = planner.push(seq, end_ns, avg, rms, request=new_request)
    returned_ns = time.monotonic_ns()
    # Kararı kullanmadan hemen önce özgün nesneyi bir kez denetle.
    if planner.take(event):
        print("Önerilen ölçüm bloğu", event["target_seq"])
    return event, returned_ns
```

- `request=None` ilk 20 bloktan sonra her 50 blokta bir istek oluşturur. Dış tetikleyicide istek geldiği blokta `True`, diğerlerinde `False` gönderin. Bir izleyici her tekne için ayrı örnek kullanır. Yeni seyirde `planner.reset()` çağırın.
- `incoming="busy"` ikinci isteğin reddidir. Aynı yanıtta ilk istek ilerleyebilir ve hatta sonuçlanabilir. `request_seq` yanıtın hangi isteğe ait olduğunu gösterir.
- `state="selected"` bir zaman seçildiğini gösterir. `temkinli` seçimde öneri yoktur. Olumlu sonuç için yalnızca `planner.take(event)` dönüşüne bakın. Bu kontrol özgün nesneyi, süreyi ve tek kullanımı doğrular. Sonucu kopyalamayın veya daha sonra kullanılmak üzere kuyruğa almayın.
- `aborted` eski isteği sonlandırır. Süresi geçen veya çıkarımı bozulan isteğe ait geri bildirim beklenmez. Bir sonraki geçerli istek önceki doğrulanmış kalibrasyonla başlayabilir. `reset` saat, sıra veya örnek tutarsızlığında tüm akış durumunu temizler. Tekrar 20 tamamlanmış blok gerekir.

## İki ayrı süre kontrolü

İstek bloğu kapanışı **R**, seçilen blok kapanışı **S** olsun. Uygulama hem karar döndürülmeden hemen önce hem de `take` çağrısında aynı monoton saate bakar. Son teslim anı `min(R + 900 ms, S + 40 ms − 20 ms)` değeridir. Tam sınır kabul edilir, 1 ns aşımda öneri verilmez.

1. **900 ms** ilk istekten itibaren izin verilen ek süredir. Kuyruk, özellik çıkarımı, ONNX ve karar süresi dahildir. `checked_ns` son iç kontrolü, örnekteki `returned_ns` çağıranın sonucu aldığı anı gösterir. Çağıran iş parçacığı arada duraklayabileceği için `take` saati yeniden okur.
2. **20 ms hazırlık payı** ayrı bir uygulama tercihidir. Mevcut sözleşme bloklar arasında 40–160 ms kabul eder. En kısa geçerli aralıkta bile en az 20 ms hazırlık bırakmak için teslimin S’den en geç 20 ms sonra yapılmasını istiyoruz. Nominal 100 ms aralıkta en az 80 ms kalır. Böylece sekizinci ek adımda seçilen bir hedef için de hazırlık bloğu korunur.

Bu denetim gecikmiş öneriyi geri çevirir. İşletim sisteminin zamanlamasını, sonraki sensör bloğunun sağlıklı gelmesini veya harici bir aygıtın ölçümü zamanında bitirmesini garanti etmez. Arşiv değerlendirmesindeki hedef zamanları ve ek bekleme tanımları ayrı tutulmuştur.

## Hangi gözlem kalibrasyona girer?

Seçilen blok `s` ise `s+1` hazırlıktır. Yalnızca kesintisiz sıradaki `s+2` bloğunun aynı IMU’dan alınmış gerçek RMS değeri kullanılır. Sürekli jiroskop çalıştığı için temkinli seçimler de gözlenir. İptal edilen, bozuk veya teslimde süresi geçen seçimlerin bekleyen kaydı iptal edilir. Kayıp, yinelenen, zaman sırası bozuk veya fiziksel olarak tutarsız bloklar bekleyen etiketi düşürür. Sensör kaynağının kimliğini, örnek sayısını ve blok oluşturma işlemini üretici doğrulamalıdır.

## Doğrulama

[Yerel çıktı](local.json) · [Tekrar betiği](../../../training/guard16.py) · [15 birim testi](../../../tests/test_guard16.py)

| Deney | Sonuç |
|---|---|
| Yedi grupta 7.977 kayıtlı istek | Korumasız V1.6 ile zaman seçimi, öneri, tahmin ve üst sınır 7.977/7.977 eşleşti. Aynı 2.772 öneri çıktı. |
| H2OmniX 01–05 sürekli kayıt | Gerçek zaman damgalı 8.663 blokta 173/173 karar ve geri bildirim eşleşti. Akışa eklenen 968 çakışan istek reddedildi. |
| 120 ms örnek aralığı | Sekizinci adımda 960 ms’ye ulaşan istek iptal edildi. |
| Çıkarım sonu 900 ms + 1 ns | Başlangıçta zaman olsa bile teslim öncesinde öneri durduruldu. |
| Son bloktan sonra 20 ms + 1 ns | İstek süresi 900 ms’den kısa olsa da hazırlık payı korunarak öneri durduruldu. |
| Gerçek ORT oturumuna yanlış boyut | `InvalidArgument` yakalandı. Dört hata deneyinin tümünde izleyen temiz istek tamamlandı ve yalnız onun hedefiyle güncelleme yapıldı. |

İlk deneyde karar girdileri ve seçilen hedeflerin RMS değerleri arşivdeki özgün kayıtlardır. Kompakt arşivin eksik boşlukları karardan sonra nötr değerlerle dolduruldu. Yeni karar öncesinde 20 gerçek blok bu değerlerin tamamının yerini aldı. Saat nominal 100 ms’dir. İkinci deney aynı 173 isteğin sürekli kaydını ayrıca kontrol eder. Bu iki sayı toplanamaz. Sürekli kayıtta fiziksel blok zamanları ve RMS değerleri aynen kullanıldı. Saat tekrarında işlem süresi sıfır modellenir.

`--wall` ayrıca 04/1167 arşiv kesitini cihazın gerçek saatiyle iki kez oynatır. Yerel ARM64 denemesinde olağan çağrı 805,107 ms sonra döndü. İkinci denemede son bloğu bilerek 35 ms kuyrukta tuttuk. Sonuç toplam 830,877 ms’de dönmesine rağmen kalan hazırlık payı nedeniyle herhangi bir öneri verilmedi. Bu iki kısa koşu donanım gecikmesinin dağılımını veya denizde canlı çalışmayı göstermez.

Takım klasöründe CPU ile tekrar çalıştırmak için aşağıdaki komutları kullanın. Sonuç yolu yeni olmalıdır. Yürütme sırasında ağ, kamera, SPI veya yönetici yetkisi gerekmez.

```sh
python -B -m unittest -v tests.test_guard16
python -B -m training.guard16 --wall --out run/guard16.json
```

## O1-14 üzerinde tekrar

[Kart raporu](board.json) 7.977 kararın ve 2.772 önerinin nominal saatle eşleştiğini gösterir. H2OmniX zaman damgalarıyla 8.663 blokta, 173 ana istek sürerken 968 ek istek reddedildi ve seçimler korundu. Buna ek olarak 04/1167 örneği cihazın kendi monoton saatinde oynatıldı. Olağan karar isteğin üzerinden 805,56 ms geçince döndü. Kuyruğa kasten 35 ms eklenen çalışmada 841,03 ms’de hazırlık süresi kalmadığı için öneri verilmedi. Bu iki süre kaydın oynatıldığı testten gelir. [Dört akış deneyi](../pace/plan.md) ve [fiziksel IMU uygulaması](../../../training/guarded_live16.py) ayrı kapsamlardır.
