# Ölçümü erteleyince ilk Doppler paketi gerçekten iyileşiyor mu?

**Kısa cevap** — Önceden kaydedilmiş iki seyir grubunda V1.6’nın seçtiği zamanlarda gelen ilk Doppler paketinin ortalama yatay hız hatası ilk fırsata göre **%2,05 ve %2,45 azaldı**. Bu farklar seyir ve paket bekleme sınırına duyarlı. Her iki grupta da daha sık karşılaşılan sonuç, hatanın aynı kalması veya artmasıydı. Veriler, sahada güvenilir bir doğruluk kazancı iddiasını desteklemiyor.

**Sistem kararı açısından en önemli sonuç** — Sensörün paket üretim hızı kararın zamanında sonuç vermesini etkiliyor. H2OmniX 01–05’te V1.6’nın seçtiği 173 anın yalnızca 77’sinde ilk DVL paketi hedeflenen hareket bloğuna yetişti. Bu grupta **hiçbir erken onay yoktu**. Aşağıdaki ana hesap, çekimser kalınan anlarda da o anda ölçüm yapılsaydı ne olacağını inceliyor.

[Önceden yazılan plan](plan.md) · [Ana tablo](primary.csv) · [Seyir dökümü](voyages.csv) · [İstek düzeyi denetim](requests.csv) · [Tekrar çalıştırma](#tekrar-çalıştırma)

## Tasarım

- [DMIAN veri kartı](https://huggingface.co/datasets/matkodu/dmian-dataset) H2OmniX üzerinde 100 Hz IMU, 5 Hz Doppler hız ölçer (DVL) ve 10 Hz referansın aynı araç koordinat sisteminde kaydedildiğini bildiriyor. [Kaynak yayın](https://doi.org/10.1016/j.conengprac.2026.106991) ve [atıf](../../../NOTICE.md). Analizde hız birimi için m/s varsayımı korunuyor. Bu kayıtlarda ayrı ham GNSS akışı bulunmuyor. Yayımlanan referansın DVL’den bağımsızlığı doğrulanamadı. Ölçtüğümüz hata, iki yatay hız vektörü arasındaki farkın büyüklüğüdür.
- İstek geldiğinde jiroskop geçmişini okuyoruz. Her adım 10 örnekten, yaklaşık 100 ms’den oluşur. İki model de son 20 tamamlanmış bloğu kullanır ve ne zaman ölçüme başlanacağını bir kez seçer. Ardından bir blok hazırlık için ayrılır. İlk fırsat, isteğin ardından hemen bir hazırlık bloğunun tamamlanmasıdır.
- Hazırlık bloğunun son IMU örneğinden kesinlikle sonra zaman damgası taşıyan ilk DVL paketini alıyoruz. Paketi değiştirme, gelecekteki paketlere bakarak en iyisini seçme veya eksik bir referansı başka paketle telafi etme yok. Yalnız puanlama sırasında paketin kendi zamanına doğrusal ara değerleme uygulanır. Referans aralığı 200 ms’yi geçerse sonuç dışlanır.
- V1.4 GRU ve V1.6’nın kilitli adayı aynı 355 istekte ham IMU akışı üzerinden yeniden çalıştırıldı. İki modelde toplam 710 seçim zamanı ve onay kararı, önceden kayıtlı yerel ve O1 CPU çıktılarıyla eşleşti. Jiroskop seçimleri bu kontrolde yerelde yeniden hesaplandı. DVL ve referans daha sonra yüklendi. Hiçbir model, eşik veya zamanlama kuralı değiştirilmedi.
- Zaman damgaları sensör kaydından gelir. O1’de taşıma, sürücü, işlemci ve ağ gecikmesi bu arşivde yok. Araç hareketine müdahale edilmedi. İleri zamanlı karar tekrarı, fiziksel deneyde nedensel etkiyi kanıtlayamaz. İncelenen seyirler önceden biliniyordu.

## Ana sonuç

Her üç yöntem de kendi hazırlığı bittikten sonra en geç 300 ms içinde ilk paketini almış olmalı. 01–05 grubunda 150/173, 12–13’te 175/182 istek ortak kaldı. Diğer 23 ve 7 istekte yöntemlerden en az biri 300 ms bekleme sınırını aştı. İlk paket ve referans her istekte mevcuttu.

| Seyir | Yöntem | Ortalama hata | İlk fırsata göre azalma | Seyir örneklemesi, orta %95 | Daha düşük / eşit / yüksek hata | İlk pakete göre ortalama ek süre |
|---|---|---:|---:|---:|---:|---:|
| 01–05 | İlk fırsat | 0,15146 | — | — | — | 0 ms |
| 01–05 | V1.4 | 0,15481 | −%2,21 | −%7,20 … +%2,21 | 49 / 45 / 56 | 418 ms |
| 01–05 | V1.6 | 0,14835 | +%2,05 | −%5,99 … +%15,00 | 58 / 33 / 59 | 445 ms |
| 12–13 | İlk fırsat | 0,07143 | — | — | — | 0 ms |
| 12–13 | V1.4 | 0,07371 | −%3,19 | −%5,79 … +%3,09 | 44 / 65 / 66 | 294 ms |
| 12–13 | V1.6 | 0,06968 | +%2,45 | −%4,36 … +%18,96 | 45 / 83 / 47 | 201 ms |

Pozitif yüzde, daha düşük ortalama hatayı gösterir. Aynı seyre ait istekleri birlikte tutarak seyirleri 5.000 kez eşli yeniden örnekledik. Beş ve iki seyirle bunlar betimsel aralıklardır. Özellikle 12–13’te iki seyirden bağımsız genelleme çıkarılamaz.

**Hareket ile hız hatası farklı sonuçlar verdi.** 01–05’in 150 eşleşmesinde V1.4, paketten önceki 10 IMU örneğinin RMS açısal hızını %12,38 azaltırken hız ölçüm hatası %2,21 arttı. V1.6’da aynı hareket büyüklüğü %8,86, hata %2,05 azaldı. Yalnız hareketin azalmasına bakmak ölçüm doğruluğunu göstermiyor.

## Zamanında karar ve zamanında paket

Yaklaşık 100 ms’lik hareket hedefi, nominal 200 ms aralıklarla kayıt yapan bir sensöre her zaman denk gelmiyor. Aşağıda 300 ms filtresinden önceki **bütün seçimler** sayıldı. [Tüm istekler](availability.csv)

| Seyir | Model | Hedef blokta ilk paket | İlk fırsatın paketinden >900 ms sonra | İlk hazırlığın bitişinden >900 ms sonra | Erken onay |
|---|---|---:|---:|---:|---:|
| 01–05 | V1.4 | 83/173 | 34 | 55 | 0 |
| 01–05 | V1.6 | 77/173 | 13 | 41 | 0 |
| 12–13 | V1.4 | 104/182 | 9 | 18 | 76 |
| 12–13 | V1.6 | 100/182 | 2 | 5 | 86 |

900 ms karşılaştırması burada DVL paketinin zamanına uygulanıyor. Ana STABIL deneyindeki IMU hedefi için kullanılan zaman sayacının başlangıç ve bitiş noktaları farklı. Satırlardaki süre aşımları otomatik olarak hatalı onay anlamına gelmiyor.

**Onay verilen ölçümlerde** 12–13’te V1.6’nın 86 onayının 85’inde ilk fırsat paketi de 300 ms içinde hazırdı. Bu 85 örnekte ortalama hata %7,97 azaldı. Hata 16 kez düştü, 24 kez arttı, 45 kez aynı paket kullanıldı. İki modelin birden onayladığı 64 ortak istekte ilk fırsata göre ortalama hata düşüşü V1.4’te %3,36, V1.6’da %4,67. Alt kümeler ne zaman onay verildiğine bağlı. 01–05 için onay başına sonuç tanımsız.

**Bir gerçek örnek** — 01’in ilk isteğinde V1.6 hazırlığı 893 ms’de, V1.4 ise 990 ms’de bitirdi. İkisinden sonra da ilk gelen paket aynıydı (1.167 ms). DVL örnekleri seyrek olduğunda daha erken hareket kararı aynı hız ölçümüne götürebiliyor. Buradaki süreler isteğin başlangıcına göre verildi.

## Sağlamlık kontrolleri

[Süre ve ofset duyarlılığı](sensitivity.csv) · [Bekleme sırası karıştırması](shuffle.csv)

| Eşleştirme kuralı | 01–05 ortak istek | V1.6 hata azalması | 12–13 ortak istek | V1.6 hata azalması |
|---|---:|---:|---:|---:|
| En fazla 100 ms | 24 | +%13,40 | 46 | +%1,36 |
| En fazla 200 ms | 133 | −%0,41 | 166 | −%0,29 |
| En fazla 300 ms, ana koşul | 150 | +%2,05 | 175 | +%2,45 |
| En fazla 400 ms | 173 | +%2,61 | 182 | +%6,57 |
| Paket tam hedef blokta | 24 | +%19,38 | 47 | −%9,33 |

- **Basit kontroller.** Beş yöntemin birlikte değerlendirilebildiği 141 ve 171 istekte V1.6 sırasıyla %0,88 ve %1,89 kazandırdı. Her zaman dört ek blok bekleyen yöntem −%0,08 ve +%7,11 verdi. Son tamamlanan blok 1,50 °/s veya altındaysa seçen ve sekizinci adımda duran kural −%6,35 ve −%2,35 verdi. Sabit dört adım, 12–13’te daha fazla hata azalması sağladı ama ortalama 397 ms ek süre istedi. V1.6’da aynı alt kümede 200 ms.
- **Bekleme dağılımı.** Her olası adımda geçerli paket bulunan 96 ve 152 istekte, seçilen adım sayılarını seyir içinde 5.000 kez rastgele yeniden dağıttık. 01–05’te 1.988, 12–13’te 2.893 karıştırma V1.6 kadar iyi veya daha düşük hata verdi. Bu geçmişe dönük kontrol, tahminin aynı bekleme dağılımına göre tutarlı üstünlük gösterdiğini desteklemiyor.
- **Referans kayması.** Aynı paketlerde referans zamanını −100, −50, 0, +50, +100 ms kaydırmak V1.6 kazancını 01–05’te %1,93–2,84 ve 12–13’te %2,19–3,05 arasında tuttu.
- **Önceki sonuçlar.** [V1.0](../../deney10.md) en yakın paketi eşleştirdi ve ilk fırsat ile GRU için 142 ortak istekte %0,57 kötüleşme buldu. [Arşiv sıralaması](../doppler/README.md) ise tamamlanmış penceredeki paketleri karşılaştırır. Oradaki %7,12 hata azalması yalnız o arşiv yöntemi içindir.

### Ana tablodan sonra yapılan ek incelemeler

[İki sürüm](head_to_head.csv) · [İstek etkisi ve onay zamanları](diagnostics.csv)

V1.6, V1.4’e kıyasla 150 ve 175 ortak istekte ortalama hızı ölçme hatasını %4,17 ve %5,47 azalttı. İlk fırsata karşı fark daha küçük. 01–05’te her defasında bir isteği dışarıda bırakınca V1.6’nın ilk fırsata göre kazancı −%1,39 ile +%3,80 arasına yayıldı. Tek bir isteğin çıkarılması sonucun yönünü değiştirebildi. Hiçbir istek bu nedenle ana deneyden çıkarılmadı.

12–13’te V1.6’nın 86 onayının 84’ü hedef blokta, 83’ü paketten önceki son 10 örnekte hareket sınırına uydu. İki koşula ve ilk pakete göre 900 ms ek süreye birlikte uyan sayı 81. V1.4’te 76 onayın 72’si üçünü birlikte karşıladı. Bu sayılar DVL’nin hız hatası için güvence sağlamaz.

## Tekrar çalıştırma

Takım klasöründe aşağıdaki komutlar ağ bağlantısı, PyTorch ve ham kayıt gerektirmeden yerel CPU’da çalışır. Python 3.12.14, NumPy 1.26.4 ve ONNX Runtime 1.21.0 ile doğrulandı.

```bash
python3 -B -m unittest discover -s tests -p 'test_benefit16.py'
python3 -B -m training.check_benefit16
```

V1.4’ün kullanılan 26 model, kod ve veri girdisi [ayrı bir özet listesi](v14.sha256) ile doğrulanır. V1.6 için [kilitli karar dosyaları](../locked.sha256) kullanılır.

[Konumsuz doğrulama matrisi](forward.npz) 10 olası adım için isteğe göre göreli zamanlar, açısal hız büyüklükleri ve referansla hesaplanmış hata büyüklüklerini içerir. Mutlak zaman, konum ve ham hız vektörleri bulunmaz. [Özet](summary.json) matris dizilerinin bütünlük bilgilerini içerir. [İstekler](requests.csv) dosyasındaki sıralar her seyrin başında birden başlar. first ilk fırsat, gru V1.4, stop V1.6, fixed4 sabit bekleme, rms basit hareket kuralıdır.

Kaynakların ham doğrulaması ayrıca yapılabilir. [Sabit sürümdeki](https://huggingface.co/datasets/matkodu/dmian-dataset/tree/2b26499bfd121d593760a967046e34332720411d) 01–05 ve 12–13 seyirlerinin imu1, dvl ve ground_truth dosyaları çalışma kopyasının run/dmian klasöründe olmalı. Önceki training.fetch11 aracının prior ve confirm seçenekleri kaynakları indirir. Farklı bir çalışma kopyası için ilk komutun --store seçeneğiyle docs ve run klasörlerinin bulunduğu takım kökü gösterilebilir. Çıktı yolunun boş olması gerekir.

```bash
python3 -B -m training.benefit16
python3 -B -m training.benefit16_report --source run/benefit16/forward.npz --out run/benefit16/report
python3 -B -m training.check_benefit16 --store .
```

Son komut, ilk paketi ikinci bir aramayla bulup referans hızının her eksenini ayrı ayrı hesaplar. 3.550 olası hedef × 5 saat kayması için 17.750 hata değeri doğrulandı. En büyük sayısal fark 2 × 10⁻¹⁶’dan küçüktü. İki hesap aynı ham veriyi kullanır.

**Sonraki saha deneyi** — Donanım tetiklemesi mümkün olduğunda isteğin, geri alınamaz kararın, gerçek paketin tesliminin ve bağımsız referans ölçümünün ortak saatte kaydı alınmalı. Örnekleme periyodu ve sensör hazırlık süresi önceden kaydedilmeli. Bu kontrol, geç gelen paketleri de sayan yeni bir seyirde yapılmalı.
