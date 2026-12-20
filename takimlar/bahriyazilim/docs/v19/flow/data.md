# Gerçek kayıt aralıklarıyla kesintisiz jiroskop akışı

H2OmniX’in 01–05 seferlerinden 173 isteği yeniden oynatmak için **85.500 gerçek IMU1 örneği** hazırlandı. Her sefer ilk paketten başlıyor ve son isteğin dokuzuncu aday hedefi tamamlanınca bitiyor. Ardışık istekler arasındaki 200 ek okuma da akışa dahil. Beş sefer arasında durum sıfırlanmalı. Bu kayıtlar önceki sürümlerde kullanıldı. Yeni bir deniz deneyi veya canlı sensör sınaması sayılmaz.

| Sefer | İstek | Örnek | Blok bitişleri arası en kısa / en uzun süre |
|---|---:|---:|---:|
| 01 | 18 | 8.800 | 69,36 / 112,08 ms |
| 02 | 49 | 24.300 | 63,00 / 124,03 ms |
| 03 | 28 | 13.800 | 67,97 / 112,87 ms |
| 04 | 44 | 21.800 | 66,72 / 121,09 ms |
| 05 | 34 | 16.800 | 62,03 / 122,92 ms |

**8.545 ardışık blok aralığının tamamı 40–160 ms içinde.** Blok on okuma içeriyor. Her okumaya eşit aralıklı 10 ms zaman etiketi atamak kayıt zamanlarını değiştirirdi. Pakette özgün zaman damgasından seferin başlangıç zamanı çıkarıldı ve fark en yakın tam nanosaniyeye yuvarlandı. İki ham paketin kayıt zamanları arasındaki fark 0,033855–50,049782 ms arasında değişti. Bunlar hareketin fiziksel olarak örneklendiği kesin zamanları göstermeyebilir.

## Yükleme ve hizalama

[Yükleyici](../../../training/flow19.py) ve [dosya özetleri](../../../data/flow19/manifest.json) ile çevrimdışı oynatma için yalnız NumPy yeterli. Her NPZ dosyası üç alan içerir.

- `ix` ilk istek için 19, sonraki istekler için 69, 119 biçiminde ilerleyen sıfır tabanlı blok indisleridir. İstek, ilgili blok kapandığında iletilir.
- `t` seferin ilk örneğine göre nanosaniye cinsinden int64 kayıt zamanıdır. Akışın ilk örneği sıfırdır.
- `x` jiroskobun üç ekseninde °/s birimine çevrilmiş float32 okumalarıdır. Mutlak saat, konum, araç rotası ve etiketler pakete alınmadı.

`continuous()` her sefer için `(key, ix, t, x)` verir. Zaman vektörü N, açısal hız dizisi N×3 boyutundadır. `streams()` aynı kayıttan istek başına 300 örnek döndürür. Bu kısa pencerelerin arasındaki okumalar yalnız `continuous()` sürümünde vardır. Akış sınaması için bu sürümü kullanın.

İlk istek örnek 0–199 ile hazırlanır. İlk kararın son 80 örneği 120–199, hazırlık aralığı 200–209, hedefi 210–219’dur. En fazla sekiz beklemeden sonra son hedef 290–299’dur. Göreli saatler, denetim ve oynatma için kullanılır. İleri zamanlar, hedef veya sonraki jiroskop okumaları karar verilirken kullanılamaz.

## Doğrulama

Önceki 168 okumanın tüm ortak jiroskop değerleri birebir eşleşti. Ortak zaman aralıklarındaki en büyük fark, yuvarlama sırasından dolayı 1 ns. Daha önce kaydedilmiş blok ortalamalarına göre en büyük mutlak fark 0,00000458 °/s, RMS hedeflerinde 0,00000147 °/s olarak ölçüldü. Karar verilebilen 1.557 aday hedefin hiçbirinde 1,50 °/s veya 900 ms sınıflandırması değişmedi. Onuncu hedefe karar verilemediği için bu akış yalnız dokuz adayı içerir.

Takım klasöründe birinci komut paketi doğrular. İkincisi eski ölçüm ve doğrulama dosyalarını da karşılaştırır. Üçüncüsü kaynaktan yeni bir dizine tekrar üretir.

```sh
python3 -B -m training.flow19
python3 -B -m training.flow19 --compare
python3 -B -m training.flow19 --build DMIAN --out yeni-akis --compare
```

[Matko Batoš ve Đula Nađ, DMIAN](https://huggingface.co/datasets/matkodu/dmian-dataset/tree/2b26499bfd121d593760a967046e34332720411d) IMU1 verileri [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) kapsamında kullanıldı. Bahriyazılım ekibi kesitleri seçti, açı hızı birimlerini ve zamanı dönüştürdü, kayıtları paketledi. Ayrıntılar [kaynak bildiriminde](../../../NOTICE.md) bulunuyor.
