# STABIL V1.8 · Deniz aracının hareketine göre model seçimi

**Karar.** Otomatik seçici, 85 km’lik seyirde ve daha önce kullanılmayan Valkyrie VI’da V1.7’ye göre daha sakin hedefler seçti. Ana kıyasta altı doğru öneri eksildi. İki CANOE sınamasında kararlar aynı kaldı. H2OmniX 01–05’te hâlâ erken öneri yok. Bu sonuçlarla V1.8’i araştırma adayı olarak tutuyoruz. Yarışma girişini değiştirmedik.

[Karar panelini aç](../../STABIL-V18.html) · [Ön plan](plan.md) · [Sabit dosyalar](locked.sha256) · [Tüm ölçümler](board/metrics.json) · [Ham iz](board/trace.npz) · [Yedi yöntemin karşılaştırması](comparisons.csv) · [Ölçüm betiği çıktısı](board/v18-durum.json)

## Bir isteğin nasıl işlendiği

1. **Hareketi özetle.** Son 20 tamamlanmış blok yaklaşık iki saniyedir. [Seçici](../../src/route18.py) jiroskop vektörlerinin kareli ortalamasının karekökünü (RMS), ardışık vektör farklarının göreli büyüklüğünü ve yön tutarlılığını hesaplar. Bu göstergeler teknenin hareketini ölçer. Dalga yüksekliği veya meteorolojik deniz durumu sınıfı üretmeyiz.
2. **Yöntemi seç.** İlk 12 tamamlanmış istekte V1.7 kullanılır. Sonraki isteklerde en fazla 96 sonucu saklarız. 40 istek önceki gözlemin zaman ağırlığı yarıya iner. Hareket özellikleri yakın olan gözlemlere daha fazla ağırlık veririz. Geçmiş azsa veya benzer hareket yoksa V1.7’ye döneriz. Tekne adı, seyir kimliği, GPS, ilerideki hareket ve istek numarası bu karara giremez.
3. **Kararı sabitle.** Adaylar V1.7’nin üçlü GRU modeli, V1.6 ve bekleme sınırı sekiz adıma indirilmiş V1.4’tür. Seçilen yöntem aynı istek içinde değişmez. Her adımda en son bitmiş bloklarla bekleme veya zaman seçme kararı verilir. Bir blok hazırlıktan sonraki hedef değerlendirilir. En geç sekizinci ek adımda zaman seçilmiş olur. Seçilen anda ölçüm önermek ayrı bir karardır.
4. **Aynı anda uyuşmazlığı denetle.** Alternatif ağ isteği onaylarken V1.7 de aynı hedefi seçip reddettiyse ölçüm önerisini durdururuz. V1.7 o anda henüz karar vermediyse gelecekteki kararını beklemeyiz. [Kuralın gerekçesi](guard.md) ve [uygulama](../../src/ensemble18.py) pakette. Bu denetimi bilinen kayıtlardaki ilk hatayı gördükten sonra ekledik. Bilinen grupları bu yüzden bağımsız doğrulama olarak sunmuyoruz.
5. **Geri bildirimi bekle.** Sürekli IMU akışında diğer iki yöntemin seçeceği anlar da gözlenebilir. Üç hedef tamamlandıktan sonra her yöntemin kendi zamanındaki gerçek hareketiyle bellek güncellenir. Seçilmeyen ağların önerileri sanaldır. Kullanıcıya yalnız seçilmiş yöntemin sonucu çıkabilir. Yeni tekneye geçerken durum sıfırlanır. Akış koptuğunda yarım sonuçlar atılır.

Ağların ağırlıkları sabit kaldı. Çevrimiçi öğrenme, hangi yöntemin benzer koşullarda daha düşük kayıp verdiği üzerindedir. Yöntem başına kayıp şu şekilde hesaplanır.

```text
log(1 + gerçekleşen RMS) + 0,65 × yanlış veya geç öneri
− 0,10 × doğru ve zamanında öneri + 0,02 × ek bekleme (saniye)
```

V1.7’ye göre eşli kazançtan belirsizlik payı ve 0,010 değişim maliyeti düşülür. Önceki benzer durumlarda V1.7’den daha yüksek ağırlıklı hata üretmiş alternatif elenir. Bunlar mühendislik tercihleri olup istatistiksel güven garantisi vermez. Farklı seferlerden verilerin aynı hafızaya girmemesi gerekir. Ölçüm cihazının IMU dışındaki gerçek hatası yalnız bu veriden çıkarılamaz.

## O1-11 CPU sonuçları

İsabet, 1,50 °/s sınırını ve ilk hedefe göre 900 ms ek bekleme koşulunu sağlayan olumlu öneridir. Aşım, hareket sınırını aşan olumlu öneridir. Hareket azalması tüm seçimler için 100 × (1 − seçilen RMS toplamı / ilk hedef RMS toplamı) olarak hesaplanır. Çekimser kalınan zamanlar bu formüle dahildir. Bu nedenle yüzde, doğru öneri oranı veya jüri puanı olarak okunmamalıdır.

| Kayıt | İstek | Hareket azalması V1.7 → V1.8 | İsabet | Aşım | V1.8 tercihleri 1.7 / 1.6 / 1.4 |
|---|---:|---:|---:|---:|---:|
| Ana kıyas | 3.286 | %14,64 → %14,65 | 2.210 → 2.204 | 27 → 27 | 3.249 / 17 / 20 |
| CANOE devamı | 859 | %14,72 → %14,65 | 606 → 606 | 11 → 11 | 851 / 8 / 0 |
| H2OmniX 01–05 | 173 | %14,27 → %14,82 | 0 → 0 | 0 → 0 | 170 / 2 / 1 |
| H2OmniX 12–13 | 182 | %6,85 → %7,34 | 88 → 88 | 1 → 1 | 164 / 1 / 17 |
| MITO 31 | 535 | %18,24 → %18,44 | 5 → 6 | 0 → 0 | 388 / 122 / 25 |
| CANOE dört kesit | 1.032 | %13,68 → %13,68 | 486 → 486 | 13 → 13 | 1.032 / 0 / 0 |
| 85 km | 1.910 | %6,31 → %10,46 | 17 → 18 | 1 → 1 | 775 / 202 / 933 |
| Seafar | 2.852 | %1,53 → %1,39 | 2.849 → 2.849 | 0 → 0 | 1.874 / 88 / 890 |
| CANOE son iki kesit | 561 | %11,21 → %11,21 | 44 → 44 | 5 → 5 | 561 / 0 / 0 |
| Valkyrie VI | 1.106 | %2,10 → %2,93 | 44 → 44 | 3 → 2 | 719 / 116 / 271 |

Toplam 12.496 istek. V1.8, V1.7’yi 9.783, V1.6’yı 556, sekiz adımlı V1.4’ü 2.157 kez seçti. Kayıt içinde 308 yöntem değişikliği oldu. İki sürümde de hedef zamanına göre geç öneri sıfır. Basit toplamda V1.7 6.349 isabet ve 61 aşım, V1.8 6.345 isabet ve 60 aşım verdi. Kayıt uzunlukları ve örnekleme yöntemleri çok farklı. Bu toplam tekne başına eşit ağırlıklı bir performans ölçütü değildir.

### Kazanç nereden geliyor?

- **85 km.** Seçici 1.135 istekte farklı bir yöntem kullandı. 784 hedef zamanı değişti. Hareket azalması 4,15 yüzde puanı arttı. Aynı hedefteki üç uyuşmazlık bir hatayı önledi, iki isabeti de engelledi. V1.4’ü sekiz adımla tek başına kullanmak burada %12,24 ile seçiciden daha yüksek hareket azalması verdi.
- **Valkyrie VI.** [STREAM verisinden hazırladığımız kayıt](novel/README.md) daha önce kullanılmamış tek bir tekneden geliyor. Adayları bu kayda uygulamadan önce [model ve karar kuralını](locked.sha256) sabitledik. Ayrı tutulan 11.060 girdi geçmişinin önceki 281.523 geçmişle birebir eşleşmesi bulunmadı. 220 hedef değişti. Bir yanlış öneri ortadan kalktı. Dokuz hedefte ulaşılabilen 153 fırsattan 44'ü yakalandı. Aynı teknede ikinci bağımsız seyir yok. Yalnız bu tekne için bile istatistiksel üstünlük iddia etmiyoruz.
- **CANOE ve H2OmniX.** Dört kesitte ve son iki kesitte V1.7 dışına çıkacak yeterli geçmiş fayda oluşmadı. 13 ve 5 hata yerinde duruyor. H2OmniX 01–05’te üç adayın hiçbiri olumlu öneri üretmiyor. Sadece aralarında seçim yapan bir mekanizma yeni bir olumlu öneri oluşturamaz. Burada [daha kısa hazırlık gerektiren V1.7 deneyi](../v17/confirm/README.md) hâlâ ayrı bir araştırma seçeneği.

### Hareket benzerliğinin faydası

[Karşılaştırma tablosu](comparisons.csv) yedi yöntemi aynı pencerelerde yeniden hesaplar. Bir satır geçmiş 40 isteği kullanan V1.7 araştırma deneyi, biri de aynı 96 istekli seçicinin hareket benzerliğini kapatan sürümüdür. İlkinde kayıp ve değişim kuralı da farklıdır. Bağlam etkisini ayırmak için yalnız ikinci yöntemi V1.8 ile karşılaştırmak gerekir.

| Kayıt | Yalnız zaman ağırlığı, isabet / aşım | V1.8, isabet / aşım |
|---|---:|---:|
| Ana kıyas | 2.205 / 27 | 2.204 / 27 |
| 85 km | 20 / 1 | 18 / 1 |
| Valkyrie VI | 40 / 2 | 44 / 2 |

Yeni teknede benzer hareketlere öncelik verilmesi dört ek isabet sağladı. Diğer iki örnekte aynı kazanç yok. V1.7’nin eski 40 kayıtlı deneyi ana kıyasta 2.159 isabet ve 30 aşım verdi. V1.8 bu deneye göre 45 ek isabet ve üç daha az aşım sağladı. 85 km’de ise eski deney %11,02 ile V1.8’in üzerinde kaldı.

### Koşullar değişirse

[Geçiş sınaması](shifts/README.md) gerçek IMU pencerelerini 28 yapay geçişle iki sıra halinde birleştirir. Tek bir kesintisiz fiziksel seyir gibi yorumlanamaz. İlk bölümler dışındaki 900 istekte V1.7 437, geçmişi koruyan V1.8 438 zamanında doğru öneri verdi. İkisinde de aşım sıfır. Hareket azalması %14,715’ten %15,214’e çıktı. İlk denemedeki bir aşım sonrasında eklenen uyuşmazlık denetimi bu sonuçlara dahildir. [Denetim öncesi sonuçları](shifts/pre_veto.csv) da sakladık.

## Donanım ve zamanlama

O1-11, Python 3.10.12, NumPy 1.26.4 ve ONNX Runtime 1.16.3 CPU ile çalıştı. Bağımlılıklar geçici dizinde tutuldu. Yeni sistem paketi ve TIDL kurulmadı. V1.7 ve V1.8 aynı hareket kayıtlarıyla karşılaştırıldı. Ham CPU karşılaştırmaları birden fazla işlemle yürüdü. Paneldeki süreler o çalışmalardandır. Eşzamanlı çalışmayan modellerin hız üstünlüğü için kanıt sayılmamalıdır.

[Yarışma betiği](board/v18-durum.json) diğer karşılaştırmalar bittikten sonra kartta tek başına çalıştı. Geçici kopyada V1.8 girişi kullanıldı, yarışma betiği değiştirilmedi. Sonuç 3.286 istekte %14,645175 hareket azalması, 2.204 isabet, 27 aşım ve sıfır geç öneri. [Karar izi](board/official.npz) aynı 3.286 isteğin doğrudan tekrarına uydu. Tüm adayların toplam işlem süresi ortalama 64,62 ms, p95 129,83 ms. Bu sayılar farklı sensör adımlarının toplam işlem maliyetidir. Fiziksel blokların gelmesini bekleme süresi dahil değildir. Ortalama ek bekleme 375,98 ms.

Karttaki 12.496 yönlendirme ve 37.488 aday kararı yereldeki tekrar ile eşleşti. Mac'te ONNX Runtime 1.21.0 kullanıldı. En büyük tahmin farkı 0,000049 °/s’den küçüktü. Bu sayımlar aynı isteklerdeki farklı hesap yollarını sayar. Fiziksel ölçüm adedini artırmaz.

### Canlı uygulama yolu

[Akış denetimi](../../src/stream18.py) zaman damgası, sıra numarası ve RMS tutarlılığını denetler. Teslim anında süre yeniden kontrol edilir. Öneri ancak aynı olay nesnesiyle ve bir kere teslim alınabilir. En kısa geçerli blok süresi 40 ms kabul edilir. Bunun 20 ms’si hazırlığa ayrıldığı için karar adımının kalan süre bütçesi en çok 20 ms’dir. Bu, yarışmanın 900 ms bekleme sınırından ayrı bir uygulama tercihidir.

[Dağıtılmış hesap sırası](../../src/paced18.py) önce seçilen ağı, gerekirse de aynı anda V1.7 kontrolünü çalıştırır. Diğer hesaplar daha sonra, her yeni blokta en fazla bir eski adım olacak şekilde tamamlanır. Kullanılan geçmiş sabittir. Sonraki gözlemler eski kararı değiştiremez. Aynı istekte en çok 27 hesap adımı gerekir. Normal isteğin aralığı 50 bloktur. Önceki iş bitmeden yeni istek gelirse uygulama meşgul yanıtı verir. Kesintide bekleyen geri bildirim silinir.

### Aynı donanımda süre deneyi

[409 eşli istek](board/timing.csv) beş ayrı hareket kaydının ilk bölümleridir. Aynı isteği iki bağımsız durumla çalıştırdık. Hangisinin önce hesaplanacağını sırayla değiştirdik. Yöntem, seçilen hedef, üç adayın tercihleri ve onay kararları her çiftte eşleşti. İki yöntemde de son karar adımı 20 ms’yi aşmadı. [Özet](board/timing.json) tek bir kartta bu yük koşullarını gösterir.

| İşlem | Birlikte | Zamana yayılmış |
|---|---:|---:|
| Karar adımı ortancası | 14,86 ms | 7,73 ms |
| Karar adımı p95 | 16,85 ms | 12,31 ms |
| Karar adımı en uzun | 17,87 ms | 14,24 ms |
| İlk adımdan seçime toplam CPU p95 | 132,29 ms | 70,44 ms |
| Tüm hesapların toplamı p95 | 132,29 ms | 133,84 ms |

Kararın açıklandığı adımın p95 süresi yaklaşık %26,9 azaldı. Tüm işlem yükü p95’te yaklaşık %1,2 arttı. Bu süreler sensörden beklenen fiziksel süreyi dışarıda bırakır. CPU için boş zaman aralığı açıldı. Fiziksel sistemin tepki süresinde aynı oranda hızlanma iddia etmiyoruz. İlk paralel deneylerde bir istek içindeki en uzun adım bazen 20 ms’yi geçti. Eşli çalışma sırasında tek deney koştuğu için yük farklıydı.


### Sensör ve süreklilik kontrolü

**O1-11’in canlı IMU’su doğrulanamadı.** ICM-20948 için beklenen kimlik 0xEA. Üç çalıştırma da 0x00 ile durdu. [Üç hata](board/imu-errors.txt), [18 salt okuma](board/identity18.txt) ve [banka ile güç kayıtları](board/bank18.txt) dosyalarda. Kimlik denetimini atlamadık. Bunun nedenini bu test ile kesin belirleyemiyoruz.

Önceki O1-14’ün sabit duruşta kaydedilmiş yaklaşık 90 dakikalık 53.979 bloğunu O1-11’de bekleme sürelerini kısaltarak işledik. Her adımın işlem ve teslim süresini gerçek işlemci saatinden aldık. Aynı kayıt iki çalışmada da altı eksik donanım örneği içeriyor. Üç istek seçimden önce kesildi. İki ek istekte seçili hedefi gördük, ancak diğer yöntemlerin geri bildirimi tamamlanmadan akış kesildi. Böylece 1.075 istek için üçlü geri bildirim alınabildi.

| 1.080 istek | [Birlikte](board/duration.json) | [Zamana yayılmış](board/paced.json) |
|---|---:|---:|
| Uygulamanın teslim aldığı ve doğruladığı | 1.074 | 1.077 |
| Hazırlık süresi nedeniyle durdurulan | 3 | 0 |
| Ölçülen sınır aşımı | 0 | 0 |
| Etkin işlem adımı p95 | 17,31 ms | 9,85 ms |
| En uzun etkin adım | 23,71 ms | 15,12 ms |
| Hızlandırılmış tekrar süresi | 90,54 sn | 93,57 sn |

[İlk olay dökümü](board/duration-events.json) ve [yeni olay dökümü](board/paced-events.json) aynı adımlardaki tercihleri saklar. Zamanlamayı değiştirmek teslimi kolaylaştırdı. Bu deney sabit konumda yapıldığından gerçek denizde hata oranı, canlı 90 dakikalık çalışma ya da fiziksel tetikleme başarısı için kanıt değildir. Mac’te on grubun bütün kayıtları yeni sırada tekrar oynatıldığında süre denetimi öncesindeki 12.496 tercihin tamamı kilitli sonuçlara uydu.

## Tekrar çalıştırma

Paketin takım dizinini açın. Yerel tekrarda Python 3.12, NumPy 1.26.4, ONNX Runtime 1.21.0 kullanıldı. Hazır ağırlıklar için PyTorch gerekmez. Mevcut çıktı klasörlerinin korunması için yeni çıktı yolları kullanın.

```sh
shasum -a 256 -c dosyalar.sha256
python3 -B -m unittest discover -s tests
python3 -B -m training.check18 --full
python3 -B -m training.check_paced18 --full
python3 -B -m training.shifts18
python3 -B -m training.analysis18
python3 -B -m training.novel18
python3 -B docs/v18/novel/check.py --prior
bash degerlendir-v18.sh
python3 -B -m training.panel18 --out run/panel18.html
```

Ayrı süre ve akış denemeleri için aşağıdaki komutlar kullanılabilir.

```sh
python3 -B -m training.timing18 run/timing18
python3 -B -m training.duration18 run/duration18
python3 -B -m training.duration18 run/paced18 --paced
python3 -B -m training.replay18 run/ten --groups legacy fresh prior seen mito holdout external canoe17 seafar novel
```

Yalnız ICM-20948 bağlı, SPI erişimi yetkili bir O1 üzerinde ve sensör tek kullanıcıya ayrılmışken `python3 -B -m training.live18 run/live18 --seconds 60 --paced` ile canlı deneme yapılabilir. Bu yol ayrıca python-periphery kullanır. Kimlik okunamazsa program ölçüme başlamaz.

[Akış dosyalarının özeti](stream.sha256) ve [ana seçici kilidi](locked.sha256) ayrı tutuldu. Zamanlama deneyi ana sonuçları gördükten sonra tasarlandı ve seçim kurallarını değiştirmedi. [Çevrimdışı panel](../../STABIL-V18.html) karar başına inceleme, seyir filtresi, zaman çizelgesi ve CSV dışa aktarımı sunar. Ekrandaki üç modelin toplam işlem süresini, son adımın teslim süresiyle karıştırmayın.
