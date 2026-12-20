# STABIL · Aynı süre beklense de GRU doğru anı daha iyi seçiyor mu?

**Bu kayıtlarda beklemeyi tekne hareketine göre ayarlamanın somut katkısı var.** Bir önceki istekte GRU’nun seçtiği bekleme adımını tekrarladığımızda ana testte ortalama 277,52 ms bekledik ve hareket %2,47 azaldı. Güncel hareketten seçim yapan GRU 277,80 ms bekledi ve %9,72 azalma sağladı. Ek 481 istekte de bekleme ortalamaları yarım milisaniyeden az ayrıldı. Hareket azalması önceki adımda %0,11, GRU’da %6,70 oldu.

Bu yerel sonuçlar, seçilen anda jiroskoptan ölçülen açısal hızın RMS değerini anlatıyor. Sonar doğruluğu, fiziksel emniyet, yeni bir teknede başarı veya yeni bir O1 ölçümü bu deneyin kapsamı dışında. Model, eşikler ve teslim dosyaları değişmedi.

## Karşılaştırma

Her satır aynı istekleri, aynı 20 × 3 jiroskop geçmişini ve en çok on aday zamanı kullanır. Hareket kazancı tüm isteklerde 100 × (1 − seçilen RMS ortalaması / ilk fırsat RMS ortalaması). Onaylanmayan istekler de hesaba girer. Ek bekleme, ilk karar anı ile seçilen karar anı arasındaki kayıtlı zaman farkıdır. Hazırlık bloğu tüm yöntemlerde ortaktır. Bekleme işlemci çalışma süresinden ayrıdır.

| Zamanı seçen kural | Ana 3.286 · kazanç | Bekleme | Sakin an | Ek 481 · kazanç | Bekleme | Sakin an |
|---|---:|---:|---:|---:|---:|---:|
| İlk fırsat | %0 | 0 ms | 2.291 | %0 | 0 ms | 254 |
| Sabit 3 adım | %1,19 | 300 ms | 2.335 | −%0,004 | 300 ms | 247 |
| Önceki isteğin GRU adımı | %2,47 | 278 ms | 2.307 | %0,11 | 282 ms | 254 |
| GRU, eski 19 blok ters sırada | %1,65 | 307 ms | 2.390 | −%2,91 | 341 ms | 254 |
| Anlık eşik | %7,32 | 460 ms | 2.504 | %2,67 | 408 ms | 277 |
| Frekans uyumu | %6,80 | 224 ms | 2.519 | %4,99 | 247 ms | 275 |
| Doğrusal tahmin | %7,14 | 388 ms | 2.525 | %4,20 | 397 ms | **299** |
| V0.8 | **%10,23** | 404 ms | **2.569** | %6,43 | 349 ms | 283 |
| TCN | %6,36 | 328 ms | 2.503 | %2,38 | 296 ms | 280 |
| **GRU** | **%9,72** | **278 ms** | **2.548** | **%6,70** | **282 ms** | **284** |

Sakin an, seçilen 100 ms boyunca RMS değeri en çok 1,5 °/s olan seçimdir. GRU ilk fırsata göre ana testte 1.554 istekte hareketi azalttı, 722 istekte artırdı, 1.010 istekte hareket aynı kaldı. Ek 481 istekte bu sayılar 203, 123 ve 155 oldu.

**Nerede geride kaldı?** Ana testte V0.8 hareketi 0,51 puan daha çok azalttı ve ortalama 126 ms daha uzun bekledi. Ek 481 istekte doğrusal tahmin 15 fazla sakin an seçti ve ortalama 115 ms daha uzun bekledi. Frekans yöntemi her iki grupta da GRU’dan daha kısa bekledi.

## Farkların belirsizliği

Aşağıdaki farklar GRU’nun ilk fırsata göre kazancından karşılaştırıcının kazancının çıkarılmasıyla elde edildi. Birim yüzde puan. Köşeli aralıklar, her kesitte on ardışık isteği birlikte alan 5.000 eşleştirilmiş dairesel blok örneklemesinin %2,5 ve %97,5 yüzdelikleri. Kesit uzunlukları sabit tutuldu. Bu aralıklar tek tek teknelerin veya farklı hava koşullarının dağılımını kapsamaz.

| Karşılaştırıcı | Ana test · fark ve yaklaşık %95 aralık | Ek 481 · fark ve yaklaşık %95 aralık |
|---|---:|---:|
| İlk fırsat | +9,72 [+8,37, +11,04] | +6,70 [+3,65, +9,74] |
| Sabit 3 adım | +8,53 [+7,03, +10,00] | +6,71 [+4,03, +9,41] |
| Önceki isteğin GRU adımı | **+7,25 [+5,87, +8,71]** | **+6,59 [+4,15, +9,15]** |
| GRU, eski 19 blok ters | +8,07 [+6,62, +9,53] | +9,61 [+6,73, +12,41] |
| Anlık eşik | +2,39 [+0,95, +3,82] | +4,03 [+1,10, +7,12] |
| Frekans uyumu | +2,92 [+1,28, +4,47] | +1,71 [−3,59, +6,15] |
| Doğrusal tahmin | +2,58 [+1,16, +3,88] | +2,50 [−0,24, +5,15] |
| V0.8 | −0,51 [−1,59, +0,48] | +0,27 [−2,15, +2,49] |

- GRU, anlık eşiğe göre ortalama beklemeyi ana testte 182 ms, ek kayıtlarda 126 ms kısalttı. Seyir bazında hareket kazancında ana testte 10 seyrin 6’sında, ek kayıtlarda 4 seyrin 3’ünde eşiği geçti.
- Önceki isteğin adımını tekrarlama kontrolünü ana testte 10 seyrin 9’unda, ek kayıtlarda 4 seyrin tamamında geçti. Her seyrin tüm kesitleri birlikte dışarıda bırakıldığında fark ana testte +6,71 ila +8,64 puan, ek kayıtlarda +5,41 ila +8,86 puan kaldı.
- 481 kayıt aynı dört CANOE seyrinin daha geç kesitleri. Model geliştirilirken önceki bölümler görüldü. Buradaki kontroller geriye dönük planlandı. Çoklu karşılaştırma düzeltmesi uygulanmadı. Tekne çeşitliliğine genelleme, çok küçük farklar veya %5 hata güvencesi için bu kanıt yetersiz.

## Onay kuralının etkisi

**Zaman seçimi** ile **olumlu öneri** farklı kararlar. Aşağıdaki deneyde her yöntemin seçtiği anda aynı, sıralı geçmişi kullanan GRU’nun tahminine aynı güven kuralı uygulandı. Her yöntemin kalibrasyonu yalnız o yöntemin daha önce biten seçimlerini kullanıyor. GRU dışındaki satırlarda onay için hâlâ GRU kullanılıyor.

| Zamanı seçen | Ana · doğru / yanlış | Ek · doğru / yanlış |
|---|---:|---:|
| İlk fırsat | 1.241 / 43 | 90 / 3 |
| Sabit 3 adım | 1.266 / 34 | 96 / 5 |
| Önceki isteğin GRU adımı | 1.290 / 51 | 108 / 7 |
| Anlık eşik | 1.651 / 46 | 141 / 7 |
| Frekans uyumu | 1.562 / 37 | 113 / 8 |
| Doğrusal tahmin | 1.697 / 45 | 147 / 6 |
| V0.8 | 1.700 / 45 | 147 / 5 |
| GRU | 1.625 / 50 | 120 / 6 |

Yanlış öneri, onaylanan anda gerçek RMS’nin 1,5 °/s’yi aşması. GRU’da 50/1.675 (%2,99) ve 6/126 (%4,76). Anlık eşikle seçip aynı güven kuralını uygulamaya kıyasla yanlış oranı farkının yaklaşık %95 aralığı ana testte −0,55 ila +1,10 puan, ek kayıtlarda −4,11 ila +4,36 puan. Bu iki yöntemin yanlış oranı farkı belirsiz kaldı. Ek 481 isteğin 120 doğru önerisinden 93’ü tek seyirde toplandı.

**GRU karar sürecinden tamamen çıkarıldığında** zamanlama için anlık eşik, onay için de son jiroskop vektörünün normu ≤ 1,5 °/s kullanıldı. Bu basit karşılaştırıcı ana testte 2.452 doğru ve 333 yanlış, ek kayıtlarda 267 doğru ve 113 yanlış öneri üretti. Kapsama çok farklı olduğundan yanlış sayısındaki farkı tek başına ağın etkisi sayamayız. Yalnız onay kuralını son norm ile değiştirmek, GRU’nun zamanını korurken ana testte 2.343 doğru ve 219 yanlış, ek kayıtlarda 245 doğru ve 64 yanlış verdi. Son norm, üç eksen ortalamalarının normudur. Hedef ise gelecekteki 100 ms’nin RMS değeridir.

**900 ms her istekte sağlanmadı.** Dokuz bekleme adımı nominal 900 ms sürüyor. Kayıt zamanlarında GRU ana testte 240, ek kayıtlarda 42 kez bu süreyi aştı. Doğru ve en geç 900 ms’de verilen öneri sayıları 1.550 ve 113. Yukarıdaki resmî tanıma uygun doğru sayıları yalnız hareket sınırını gözetir.

## Nasıl denetlendi?

1. Seçiciye her adımda yalnız o ana kadar ulaşılabilen 20 jiroskop bloğunun kopyası verildi. Hız etiketi karardan sonra açıldı. İlk fırsat ve sabit üç adım modellerin zaman seçimini tamamen devre dışı bırakıyor. Önceki adım kontrolü her yeni kesitin başında üç adımla başlıyor, sonra yalnız önceki tamamlanmış isteğin seçtiği adımı kullanıyor. Ortalama bekleme yakınlığı ölçülmüş bir sonuç.
2. Geçmiş sırası kontrolünde son vektör aynı kalıyor, daha eski 19 blok ters çevriliyor. Hareket büyüklükleri korunuyor fakat sıralamada yapay bir süreksizlik oluşabiliyor. Bu olumsuz kontrol fiziksel seyir performansı tahmini olarak kullanılmamalı.
3. `training/baselines10.py` ile daha önce yayımlanmış yedi yöntemin son 1.600 ve ek 481 istekteki kazanç, bekleme ve sakin an sonuçları tekrarlandı. Tüm 3.286 + 481 karar ayrıca değiştirilmemiş `src.evaluate10.measure` ile karşılaştırıldı. Ana 3.286 istekte arşivdeki O1 GRU seçimleri ve onayları birebir eşleşti. Ek 481 için `docs/card10/fresh10.json` içindeki seyir özetleri eşleşti. V1.6’daki ayrı 1.032 kayıt bu kontrolün dışında.
4. İkinci çalıştırmada dört çıktı da bayt düzeyinde aynı kaldı. Gelecekteki jiroskop örnekleri değiştirilerek önceden verilmiş 1.076 kararın değişmediği ayrıca kontrol edildi.

## Çalıştırma

Python 3.12.14, NumPy 1.26.4 ve ONNX Runtime 1.21.0 ile yerel CPU’da çalıştırıldı. İlk komut kayıtlı çıktıları denetler, ikincisi yeni bir dizinde sonuç üretir. İlk komut yazılım sürümleri ve işlemci bilgisi dahil dosya özetlerini birebir denetler. Farklı ortamlarda ikinci komutla sayısal sonuçları karşılaştırın. Bu klasörde özgün proje yerleşimi korunuyorsa `--root` gerekli değildir.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B dogrula.py --root /proje/takimlar/bahriyazilim
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B katki.py --root /proje/takimlar/bahriyazilim --out tekrar
```

- [Özet ve eşleştirilmiş aralıklar](sonuc/summary.json) içinde `gru` aynı GRU onay kuralını, `last` son vektör normuyla onayı gösterir.
- [Seyirler ve her seyri dışarıda bırakan karşılaştırma](sonuc/by_voyage.json)
- [Her istek ve her yöntem için sonuçlar](sonuc/paired.csv.gz) toplam 37.670 satır içerir.
- [Girdilerin SHA-256 özetleri](sonuc/input_manifest.json) ve [tekrar doğrulama günlüğü](tekrar.log)
