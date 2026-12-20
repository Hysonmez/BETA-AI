# H2OmniX · Sürekli kayıttan ilk uygun kesiti alma

Sensör zaten kayıt yapıyorsa, hareketin azaldığı bir kesiti **tamamlandıktan sonra** ayırabiliriz. 173 isteğin 19’unda uygun kesit bulundu. İstekten itibaren 900 ms içinde **17 kesit teslim edilebildi**. 154 istekte uygun hedef çıkmadı. Bu seçenek önceden tetikleme gerektiren bir cihazda işe yaramaz. Sonuçlar yapay zekânın erken öneri puanına eklenmez.

## Seçim ve teslim

[Seçici](../../../src/buffer110.py) yalnızca sıradaki üç eksenli jiroskop ölçümünü (°/s), sıra numarasını, zaman damgasını ve istek işaretini alır. İstekten sonraki 10 okumayı hazırlığa ayırır. Ardından en çok dokuz ayrı onar örneklik hedefi **son okuma gelince** değerlendirir. Üç eksenin kareleri toplamının ortalamasının karekökü 1,50 °/s veya altındaysa ilk eşleşmede durur. Daha sakin bir kesit beklemez.

- **Hedef süresi** ilk hedefin sonuyla seçilen hedefin sonu arasındaki farktır. 19 eşleşmede en çok 779,38 ms geçti.
- **Teslim süresi** istekten itibaren kullanılabilir sonuca kadar geçen süredir. Her iki sürenin sınırı 900 ms. DMIAN-02’de 1919 numaralı istek 986,91 ms, DMIAN-04’te 269 numaralı istek 919,50 ms sürdü. İki geç eşleşmenin yalnız bilgisi kaydedildi.

| Varsayılan ek gecikme | Uygun hedef | İstekten 900 ms içinde teslim |
|---:|---:|---:|
| 0 ms | 19 | 17 |
| 20 ms | 19 | 17 |
| 50 ms | 19 | 16 |
| 100 ms | 19 | 14 |

Bu tablo beş bilinen seyirdeki 85.500 ham ölçümün kendi saatleriyle tekrar oynatılmasına dayanır. Gecikme her pakete sabit eklenir. İlk satır ideal üst sınırdır. Canlı sensör, fiziksel aktarım ve kart gecikmesi burada ölçülmedi.

## Örnekleme duyarlılığı

Aynı jiroskopla ve aynı eşikle yapılan yeniden hesapta 19/19 eşleşme tanım gereği uygun. Nominal 100 Hz akışta on okuma her seferinde tam 100 ms'yi temsil etmiyor. Aşağıdaki kontroller seçimden sonra yapıldı.

| Denetim | Eşleşen 19 | Zamanında teslim edilen 17 |
|---|---:|---:|
| Başlangıçtan 100 ms, bir sonraki örneğe kadar sabit değerle süre ağırlıklı RMS | 17 | 15 |
| Bitişe kadarki son 100 ms içindeki tüm örneklerle RMS | 18 | 16 |
| En yakın zaman merkezli IMU2 ve IMU3 ölçümleri birlikte | 17 | 15 |
| Üç denetim birden | 16 | **14** |

DMIAN-02/1769 ve DMIAN-04/1869 süre ağırlıklı hesapta sırasıyla 1,513 ve 1,564 °/s oldu. DMIAN-01/669’da IMU3 değeri 1,508 °/s. Diğer sensörlerin zaman merkezi farkı en çok 34,56 ms. Bu denetimler bağımsız tekne doğrulaması sağlamaz. Eşzamanlı bir başka cihazın veri kalitesindeki değişim ölçülmedi.

## Akışa ekleme

`BufferedSelector.push(seq, stamp_ns, gyro, request=...)` çağrısını her okumada yapın. İlk istek için 10 okuma gerekir. Yeni istek başlamadan önceki istek kapanmalıdır. Sonuç döndüğünde **hemen** `take(result)` çağırın. Teslim edilebilir kesit varsa başlangıç numarası, 10 zaman damgası, ham üçlüler ve RMS tek seferlik döner. Süre aşımı, kesit yokluğu veya araya yeni bir örneğin girmesi halinde `None` döner.

Alım ve karar saatleri aynı monoton nanosaniye kaynağına dayanmalıdır. Canlı akışta cihaz sıra sayacını kullanın. Arşivde sıra dosya içindeki fiziksel satır sırasıdır. Kaydın öncesinde kaybolan paketler kesin saptanamaz. Sıra atlaması, tekrarlanan veya geri giden zaman, 50 ms üzeri ara, on adımda 40–160 ms dışında süre, 100 ms'den eski veri, bozuk ya da donmuş akış `TelemetryFault` ile seçimi sıfırlar. DMIAN-01’de istekler arasındaki 50,05 ms boşluk bir sıfırlamaya yol açtı. Hiçbir etkin istek kesilmedi.

## Tekrar üretim

Takım klasöründe çalıştırın. `--profile` yerel işlem süresini ayrı yazdırır.

```sh
python3 -B -m training.buffer110 --out run/buffer110 --profile
python3 -B -m unittest discover -s tests -p test_buffer110.py
```

[İstek dökümü](requests.csv) · [Seyirler, gecikmeler ve dosya özetleri](summary.json) · [Denetim kodu](../../../training/buffer110.py)
