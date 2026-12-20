# H2OmniX · Sürekli kayıtta tam 100 ms seçimi

**173 isteğin 16’sında** hem son on okuma hem de tamamlanmış 100 ms boyunca hesaplanan hareket 1,50 °/s sınırını karşıladı. İlk uygun kesitlerin en geç olanı, isteğin ardından **877,883 ms** içinde kapandı. 157 istekte uygun kesit teslim edilemedi. Bu sonuç, paketlerin gecikmeden işlendiği kayıt tekrarı için geçerlidir.

Bu seçenek sürekli kayıt yapan bir cihazda hangi kesitin saklanacağını belirler. Ölçüm sonradan seçildiği için erken öneri veya yapay zekâ başarısı olarak sayılmaz.

## Sabit bloklara göre ne değişti?

| Kural | 900 ms içinde uygun kesit bulunan istek |
|---|---:|
| [Sabit bloklar](../buffer/README.md), yalnız on okuma | 17 |
| Her yeni örnekte yalnız son on okuma | 18 |
| Her yeni örnekte yalnız son 100 ms | 16 |
| **Her iki koşul aynı anda** | **16** |

Kaydırmalı deneylerin tümünde iki hesabı da yapacak kadar veri birikmesi beklendi. DMIAN-02/1769 ve DMIAN-04/1869’da on okuma uygundu, fakat tam süre koşulu karşılanmadı. DMIAN-04/269’da ilk uygun sabit blok 919,50 ms’de kapanmıştı. Yeni yöntem aynı istekte 877,88 ms’de uygun kesiti buldu.

## Karar anı ve teslim

1. [Akış seçicisi](../../../src/window110.py) istekten sonra ilk on okumayı hazırlığa ayırır. Hazırlıktan sonraki ilk okuma 100 ms'lik aralığın başlangıcından sonra geliyorsa bekler.
2. Her yeni okumanın zamanı `t` olsun. Son 10 ölçümün üç eksenden hesaplanan RMS değerine ek olarak `[t − 100 ms, t)` aralığında süre ağırlıklı RMS hesaplanır. Her ölçüm sonraki pakete kadar sabit kabul edilir. Sol sınırı kesen aralığın yalnız pencere içindeki kısmı sayılır. Kapanış okuması ilk hesaba katılır, ikinci hesapta süre almaz.
3. İki değer de en fazla 1,50 °/s olduğunda arama durur. İlk uygun kesit tek seferde alınır. `take()` anında istekten bu yana en fazla 900 ms ve son örnekten bu yana en fazla 100 ms geçmiş olmalıdır. Geç teslim reddedilir.

Teslimlerde 100 ms boyunca 8–12 farklı okuma süreye katkı yaptı. En uzun paket aralığı 47,31 ms oldu. Zaman damgalarına göre aralık tam 100 ms olsa da paket aralarındaki fiziksel hareket doğrudan bilinmiyor. [Zaman ve örnek denetimleri](../../../src/buffer110.py) beş seyirde yalnız bir kez seçiciyi sıfırladı. Bu kesinti DMIAN-01’de bir istek etkin değilken gerçekleşti.

[Ham kayıtlardan](../../../data/flow19/manifest.json) 85.500 okuma sırayla işlendi. Seçici ilk eşleşmede durduğu için 11.361 kontrol yaptı. Sonrasında ayrı bir hesap 12.060 olası bitişi taradı ve seçilen her kesitin ilk uygun kesit olduğunu doğruladı. İki koşulu karşılayan 225 örtüşen bitiş toplam 16 isteğe aittir. Bu beş seyir geliştirmede görüldü.

## Gecikme payı ve tekrar üretim

İdeal teslim zamanlarına sabit 0, 20, 50 ve 100 ms eklenirse sırasıyla 16, 16, 15 ve 14 kesit süreye yetişir. Bu hesapta gecikme sabittir. `--profile` ise her pakette yerel işlem süresini ve önceki paketten kalan beklemeyi hesaba katar. `--lag-ms` alımda, `--handoff-ms` teslimde ek gecikme uygular. Bu süreler kayıt saatine eklenir. Fiziksel hat üzerinden gecikme ölçülmez.

```sh
python3 -B -m training.window110 --out run/window110 --profile
python3 -B -m training.window110 --out run/window110-lag --profile --lag-ms 20 --handoff-ms 5
python3 -B -m unittest discover -s tests -p test_window110.py
```

[İstekler](summary.csv) · [Sayım ve dosya özetleri](summary.json) · [Tekrar ve denetim kodu](../../../training/window110.py)
