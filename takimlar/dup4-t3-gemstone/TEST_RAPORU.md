# Test raporu

Tarih: 19 Aralık 2026. Bu rapordaki süre ve F1 değerleri geliştirme bilgisayarındaki çıkarımdır. Sentetik sonuç fiziksel başarı değildir.

Eğitim ortamı, kullanılan donanım ve eğitim parametreleri `docs/EGITIM_VE_KART.md` içindedir. Eğitim süresi kart çıkarım süresi değildir. Kart üzerindeki çıkarım ve hızlandırıcı performansı `O1_TEST_RAPORU.md` içinde ayrı durur. Bu makinede TIDL yoktur. Yerel CPU süresi O1 sonucu değildir.

## Karar motoru denetimi

130 karede iki gözlem yöntemi dolu segman F1 değerini 0,9091 verdi. Aynı koşuda E01 için ham sayım TP 0, FN 36 idi.

Bu iki sayı aynı olayı ölçmez.

- 0,9091, son iki gözlem FULL olduğunda segmanın dolu sayılmasıdır. TP 75, FP 0, FN 15.
- Ham FN 36, eksik aşamada ilk kareden sonraki her kareyi E01 hedefi sayar.
- E01 sözleşmesi iki görünür ve tutarlı boş kayıt ister. UNKNOWN boş sayılmaz.
- Bu 36 karenin hiçbirinde art arda iki boş kanıt oluşmadı. 40 eksik karenin tamamında segman kararı UNKNOWN kaldı.
- Değerlendirme protokolüne göre gerçek karar noktası `expected.json` ile etiketlenir. Bu sentetik oturumlarda böyle bir etiket yoktur. Protokol karar noktası sayısı 0'dır.
- Sözleşme karar noktası sayısı da 0'dır. Düzeltilmiş E01 sayımı TP 0, FP 0, FN 0'dır.

Karar kuralı değiştirilmedi. Eşik gevşetilmedi. Ayrıntı `gelistirme/v24/karar_denetimi.json` içindedir.

## Dolu tespit ve eksik karar

| Ölçüm | F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: |
| OpenCV iki gözlem, dolu segman | 0,9091 | 75 | 0 | 15 |
| OpenCV, eksik segman kararı | 0,0000 | 0 | 0 | 40 |
| V21, dolu segman kararı | 0,0000 | 0 | 0 | 90 |
| V21, eksik segman kararı | 0,0000 | 0 | 0 | 40 |

## Demonstrasyon

Hepsi sentetiktir. `gercek_basari` yanlıştır.

| Senaryo | Model | Çıkarım | Sonuç |
| --- | --- | --- | --- |
| Başarılı pul düzeltmesi, aynı k03 kareleri | V20 ve V21 | Gerçek | E01 pul, PLAN_FOUND, Verify SUCCESS |
| Başarısız düzeltme, aynı k03 kareleri | V20 ve V21 | Gerçek | T04 pul MISSING, E01 sürüyor, Verify FAILED |
| Belirsiz görüntü, aynı k03 kareleri | V20 ve V21 | Gerçek | Kapak yuvayı kapatır. Pul UNKNOWN kalır. Verify UNVERIFIED |
| Eksik pul k03 T01-T02 | V20 ve V21 | Gerçek | Pul yok. E01 ve E03 yazıldı. Plan `e03_kanit_yok` |
| Eksik pul k03 T03-T04 | V20 ve V21 | Gerçek | Etiket ve görüntüde pul vardır. Son kare FULL yanlış kutu değildir |
| Yanlış montaj sırası, c03 | V21 | Gerçek | Görüntüde pul yok, segman görünür. V21 segmanı 0,25 güvenin altında da kutulamadı. E01 yazıldı, E03 yazılmadı |
| Yanlış montaj sırası, aynı c03 kareleri | V20 | Gerçek | Segman kutulandı. T05 üzerinde E01 ve E03 yazıldı. Plan `unknown_hedef` |
| Başarısız düzeltme, c03 | V21 | Gerçek | T05 E01. Sonraki karelerde yuva UNKNOWN. Verify UNVERIFIED |
| Eksik segman | V21 | Gerçek | E01 yok. Segman UNKNOWN kaldı |

V20 FAILED ile V21 UNVERIFIED karşılaştırması aynı kaynak karelerde yapılınca fark kalmadı. Önceki UNVERIFIED, k03 kareleri değil c03 kareleriydi. c03 son karelerinde pul yuvası okunamadığı için UNVERIFIED korunur.

Yetersiz yuva durumunda YOLO kutusu artık FULL yazmaz. Eşik gevşetilmedi.

Çalışan V20 pul demonstrasyonu korundu. V21 başarılı pul düzeltmesi sentetik Verify SUCCESS verdi.

## Yeniden gözlem

Kanıt yetmeyince ekran hata kodu yazmadan gözlem talebi gösterir. Aynı mesaj art arda yeni uyarı sayılmaz. Talep E01 veya MCRA planı değildir.

## Eğitim ve kart ayrımı

Kayıtlı V19, V20 ve V21 ürün koşuları kişisel bilgisayar CPU’sundadır. V22 hedef adayı RTX 5070 Ti Laptop GPU üzerindedir ve ürün modeli değildir. Bu eğitim kayıtları aşağıdaki sentetik çıkarım tablosunun yerine geçmez. O1 kartında yalnız V19 jüri koşusu ARM CPU üzerinde ölçüldü; değerler README sonuç tablosundadır. TIDL ölçülmedi.

## Beş parça uçtan uca testi

20 Aralık 2026. `tests/test_e2e_bes_parca.py` kontrollü gözlem satırını Observation, karar, MCRA ve Verify zincirinden geçirir. YOLO çalışmaz. Görsel doğruluk ve fiziksel başarı ölçülmez.

- Mil, rulman, pul, segman ve kapak görünürken ilk kare UNKNOWN, ikinci kare FULL. Hata kodu yok.
- Görünür boş pul veya segman yuvası iki karede MISSING ve E01 verir. Plan PLAN_FOUND. Yeni gözlem olmadan Verify UNVERIFIED.
- Hiç görülmeyen parça UNKNOWN kalır. Üretim reçetesi hata kodu yazmaz.

Eski `src/vision/adapter.py` ile 4 alt test kaldı, 1 test çöktü. NaN veya sonsuz koordinatlı kutu geçerli sayılıyordu; pul ve segman bu kutuyla FULL çıkıyordu. Bozuk kutulu `yuva: bos` satırı boş yuva kanıtına dönüşebiliyordu. Metin olmayan `part_id` `TypeError` veriyordu. Düzeltmede kutu koordinatı sonlu olmalıdır, boş yuva yalnız kutu hiç yokken kabul edilir, geçersiz kimlik elenir. Eşik değişmedi. `yuva.py` boş yuvada kutuyu zaten `None` yazar; gerçek hat bu düzeltmeden etkilenmez. K03 pul ve segman çelişkisinin kök nedeni bu değildir; insan etiketi bekler.

## Otomatik testler

20 Aralık 2026. `testleri-calistir.ps1` ile `tests/test_*.py` altındaki 46 dosya tek tek çalıştı. Hepsi geçti. `test_yuva.py` eksik dosya uyarısı verdi; bu uyarı testin beklenen yoludur.

Resmi `olcum/kontrol.py`, yalnız git'e girecek dosyalardan oluşan kopyada Linux altında "uygun" verdi. Windows'ta görülen `degerlendir.sh` sözdizimi hatası, WSL bash'in ters bölülü yolu okuyamamasıdır; Git bash `bash -n` ile betik geçer.
