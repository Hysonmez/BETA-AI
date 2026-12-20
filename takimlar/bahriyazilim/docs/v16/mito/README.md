# STABIL V1.6 · MITO’da az öneri verilmesini ölçüm biçimi açıklıyor mu?

**Kısa cevap** — Yönelimi daha seyrek kaydedip hız hesabında kullanmak zaman seçimini etkiledi. Bu işlem CANOE’de MITO’daki kadar düşük bir öneri sayısına yol açmadı. Gerçek MITO kayıtlarında örnekleri sürelerine göre ağırlıklandırmak da tek isabeti değiştirmedi. Tekne, seyir koşulları, sensör donanımı ve bilinmeyen üretici filtrelerinin ayrı katkılarını bu deneyle belirleyemiyoruz.

[Deneme planı](plan.md) · [Tüm seyirler](comparison.csv) · [Veri tutarlılığı](build.json) · [Karar denetimi](audit.json)

## Aynı CANOE seyri, farklı kayıt biçimi

Dört seyrin sonraki bölümlerindeki aynı 859 isteği V1.4’ün sabit GRU modeli ve hata payı ile yerel CPU’da çalıştırdık. Her yönteme yalnız kendi ölçümlerini verdik. Tabloda sonuçları **özgün CANOE jiroskop hedefleri ve özgün zamanlarıyla** puanladık. 775 istekte uygun bir fırsat vardı.

| Girdi | Öneri | İsabet | Hareket sınırını aşan | Geç | Bekleme | Hareket azalması |
|---|---:|---:|---:|---:|---:|---:|
| Doğrudan jiroskop | 477 | 437 | 18 | 22 | 277 ms | %11,46 |
| MITO zamanlarında yönelimden hesaplanan hız | 553 | 508 | 20 | 25 | 256 ms | %10,88 |
| Aynı zamanlarda 0,01°’ye yuvarlanmış yönelim | 509 | 490 | 11 | 8 | 218 ms | %10,96 |
| Yuvarlama ve ikinci zaman eşlemesi | 467 | 443 | 17 | 7 | 212 ms | %10,26 |
| Yuvarlama ve üçüncü zaman eşlemesi | 484 | 455 | 23 | 6 | 210 ms | %10,05 |

**İsabet** için önerilen andaki hareketin 1,50 °/s veya altında ve ek beklemenin en çok 900 ms olması gerekiyor. Hareket azalması, çekimser kalınan istekler dahil, bütün seçimlerdeki ortalama RMS açısal hızın ilk fırsatlara göre değişimidir. Bekleme, ilk fırsat ile seçilen an arasındaki ortalama süredir.

- İlk yuvarlama deneyinde seçilen an 369 istekte, öneri durumu 146 istekte değişti. 107 yeni isabet kazanılırken 54 eski isabet kaybedildi. Net 53 ek isabetin 34’ü tek seyirden geldi. Aynı anda ortalama hareket azalması 0,50 yüzde puan geriledi.
- Toplam 8.590 adayın 486’sı hareket sınırının diğer tarafına geçti. Dönüşüm 367 adayı sakin, 119 adayı daha hareketli gösterdi. Yalnız dönüştürülmüş hedeflerle puanlarsak 793 fırsat ve 493 isabet sayıyoruz. Özgün hedeflerle bunlar 775 ve 490.
- Bu gözlemler yeni bir model kazanımı olarak yorumlanmamalı. Aynı veriler üzerinde farklı kayıt biçimlerini sınadık. Başlangıç zamanlarını değiştirince isabet sayısı 443 ile 490 arasında kaldı.

## Hareketli tekne ve gerçek MITO

| Veri | İstek | Fırsat | Uygun an seçilemedi | Ham tahmin yüksek | Pay engelledi | İsabet |
|---|---:|---:|---:|---:|---:|---:|
| H2OmniX 01–05, özgün | 173 | 20 | 16 | 4 | 0 | 0 |
| H2OmniX 01–05, MITO saatleri ve yuvarlama | 173 | 20 | 16 | 4 | 0 | 0 |
| MITO 31, özgün | 535 | 125 | 56 | 53 | 15 | 1 |
| MITO 31, örnek süresine göre ağırlıklı | 535 | 125 | 56 | 54 | 14 | 1 |

H2OmniX’teki dört dönüşümde de hiçbir ön öneri çıkmadı. Hareketin yüksek olduğu bu kayıtlarda özgün V1.4 modeli için ilk incelenecek sorun 20 fırsatın 16’sında yanlış anın seçilmesi.

Gerçek MITO üzerinde ayrıca her 100 ms kutusundaki hızlara örneğin süresiyle orantılı ağırlık verdik. Bu ek kontrol ilk CANOE sonuçlarından sonra yapıldı. Özgün hedeflere göre 535 kararın 33’ünde zaman değişti. Tek öneri aynı kaldı. Seçilen anın ortalama mutlak tahmin hatası 1,204’ten 1,168 °/s’ye düştü. MITO için doğrudan ölçülmüş karşılaştırma jiroskobu olmadığından burada her iki hedef dizisi de yönelimlerden türedi.

İstek başlangıcında son 20 bloktaki ortalama jiroskop vektörlerinin RMS büyüklüğünün ortancası CANOE’de 1,07, MITO’da 4,98, H2OmniX’te 13,31 °/s. Kayıtlar farklı hareket aralıklarını temsil ediyor. Özgün on hedefin tamamı üzerinden hesaplanan hız dağılımının ilk yüzdelik değeri sırasıyla 0,62, 0,95 ve 1,14 °/s. Bu sayılar sensör gürültüsünü tek başına ölçmez.

## Yöntem ve sınırlar

1. MITO 31’in üç kaydından V1.4 ile aynı 535 geçerli zaman penceresini çıkardık. 68.525 örnek aralığının 39.745’i 20 ms, 28.755’i 30 ms idi. Kalan 25 aralık 10 veya 40 ms sürdü. İlk geçerli örnekten önceki zaman farkını da koruduk.
2. Her CANOE veya H2OmniX isteği için 310 jiroskop örneğini nominal 10 ms’lik gövde dönüşleri olarak ele aldık. Gerekirse bir önceki bloğun iki örneğini de kullandık. Her kesiti birim yönelimden başlatarak dönüşleri kuaterniyonlarla birleştirdik. Örnekleme ve yuvarlama öncesinde yönelimlerden yeniden elde edilen hızların en büyük mutlak farkı 5 × 10⁻¹² °/s altında kaldı.
3. Yönelimleri ölçülmüş MITO zamanlarında aldık. İkinci koşulda Z–Y–X açılarını PRDID ile aynı iki ondalık basamağa yuvarladık. Ardışık göreli dönüşleri örnek sürelerine bölüp 100 ms kutularında topladık. Her hız örneği, sağ ucu tamamlanan kutuya aittir. İlk 20 kutu geçmiş, bir kutu hazırlık, son 10 kutu olası hedeflerdir. Zaman ilerledikçe geçmiş de ilerler.
4. Saat dizilerini sırayla döndürdük. Önceki örneğin bulunmadığı ilk istek, tam sıfırda başlayan bir saat dizisiyle aynı seyir içinde yer değiştirdi. İki ek tekrarda sıra 178 ve 356 kaydırıldı. Her CANOE denemesinde 535 dizinin tamamı kullanıldı. Tekrarlar yeni bağımsız seyir sayılmaz.
5. Kaynakla eşlemede nominal 310 örneğin ilk ve sonu arasındaki süre 3,09 s kabul edildi. CANOE’de gözlenen en büyük sapma 0,044 ms, kümeli H2OmniX damgalarında 31,14 ms idi. H2OmniX dönüşümü yalnız nominal süre duyarlılığını gösteriyor. Puanlamada özgün zamanlar korundu. Gerçek MITO’da V1.4 gibi nominal blok süreleri kullanıldı.
6. Her yöntem önce kendi kararını verdi ve yalnız kendi gözlediği sonucu sonraki isteklere aktardı. Karar sonrasında aynı izi iki hedef dizisiyle puanladık. CSV’de `target=source` özgün, `target=sensor` o yöntemin kendi hedeflerini gösterir. Etiket geçişleri için `target=source` satırları okunmalı. `fresh` CANOE, `prior` H2OmniX 01–05, `mito` MITO 31 grubudur. `voyage=all` o grubun toplamıdır.

Bu deneyde GGA damgalarının yönelim ölçüm anlarını yeterince temsil ettiği varsayıldı. PRDID zaman eşleme hataları, cihaz gecikmesi, üretici filtreleri ve gerçek deniz performansı ayrıca ölçülmedi. Daha önce incelenmiş kesitler kullanıldı. Deney sonuçlarıyla eşik ayarlanmadı.

## Yeniden çalıştırma

Takım klasöründe NumPy ve ONNX Runtime ile aşağıdaki komutlar ağ bağlantısı, eğitim veya karta erişim gerektirmez.

```bash
python3 -B -m unittest tests.test_mito16
python3 -B -m training.mito16
```

[Kontrol betiği](../../../training/mito16.py) V1.4’ün O1-14 üzerinde kaydedilmiş 1.567 zaman seçimi ile önerisini yerel özgün yollarda tekrar denetler. Dönüştürülmüş yollar yerelde çalışır. [Girdiler](chains.npz) yalnız türetilmiş blok vektörleri, RMS hedefleri ve göreli sıra numaraları içerir. Betik özetleri yeniden hesaplayıp saklanan CSV ve JSON ile karşılaştırır. Platform ve ONNX Runtime sürümü küçük kayan nokta farklarına neden olabilir.

Ham kaynakları ayrıca edinmiş olanlar [üretim betiğiyle](../../../training/build_mito16.py) yeni bir klasörde kontrolü baştan üretebilir. `KAYNAK` altında CANOE parçaları `bahrirota-stabil-v14/lab/training-run/new-<seyir>.raw`, MITO paketi `bahrirota-stabil-v14/lab/mito-bundle.zip`, DMIAN verileri `bahrirota-stabil-v11/STABIL/run/dmian/<sıra>-imu1.npy` olmalıdır. Üretim betiği kaynak özetlerini denetler.

```bash
python3 -B -m training.build_mito16 KAYNAK --out run/mito16
python3 -B -m training.mito16 --folder run/mito16 --write
```

## Kaynaklar ve değişiklikler

[Kaynak ve birim varsayımları](../../../NOTICE.md) geçerlidir. [CANOE, UTIAS ASRL](https://registry.opendata.aws/canoe/) ile [Niazmand Bilandi, Roshan, Mancini ve Vitiello, MITO 31 V1](https://doi.org/10.17632/pz37h8vtjt.1) verileri [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) kapsamındadır. [Matko Batoš ve Đula Nađ, DMIAN](https://huggingface.co/datasets/matkodu/dmian-dataset/tree/2b26499bfd121d593760a967046e34332720411d/test) için [Apache 2.0](../../DMIAN-APACHE.txt) geçerlidir. Ekip, yukarıda açıklanan yönelim, örnekleme, yuvarlama ve ağırlıklandırma dönüşümlerini uyguladı. Kaynak sahiplerinin onayı ima edilmez.
