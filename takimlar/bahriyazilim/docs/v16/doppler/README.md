# Doppler arşivi · Ağa güvenmek ne zaman işe yarıyor?

**V1.6 yerel kontrolü** · 20 Aralık 2026 · H2OmniX / DMIAN 01–11

Doppler hız ölçerinin (DVL) tamamlanmış 900 ms’lik kayıt penceresinden bir paket seçiyoruz. Basit kural, yatay hız büyüklüğü en düşük paketi tutuyor. Ağ, yalnız iki paket arasındaki puan farkı iç doğrulamada belirlenen eşiği aşarsa bu seçimi değiştiriyor. Hatayı, seçilen paketin kendi zamanındaki yatay hız vektörü ile referans arasındaki Öklid uzaklığıyla ölçüyoruz. Hız birimi için önceki sürümdeki m/s varsayımı korunuyor.

**Sonuç.** Eşikli ağ 629 kararın 72’sinde seçimi değiştirdi. Bunların 63’ünde hata azaldı, 9’unda arttı. Diğer 557 seçim aynı kaldı. Bütün pencereleri birlikte sayınca en düşük hız kuralına göre ortalama hata **%7,12** azaldı. Etiketleri pencere içinde karıştırarak 20 defa baştan eğittiğimiz deneylerde en yüksek kazanç %1,37 oldu.

Bu bulgu, aynı teknenin incelenmiş kayıtlarında paketlerin sıralanması için anlamlı bilgi bulunduğunu destekliyor. Erken ölçüm zamanlama modelinin başarı oranı ayrı ölçülür. Bu deneyden yeni bir teknedeki doğruluk, canlı DVL başarısı veya TIDL hızlanması çıkarılamaz.

## 1 · Yeniden eğitim ve karşılaştırma

| Paket seçimi | Ortalama hata | En düşük hıza göre azalma | Kaynak |
|---|---:|---:|---|
| İlk gelen | 0,16619 | −%9,83 | Önceki arşiv |
| En düşük yatay hız | 0,15132 | %0,00 | Tekrar |
| Hız ve açısal hızı birlikte kullanan kural | 0,14632 | %3,31 | Önceki arşiv |
| Doğrusal model | 0,14404 | %4,81 | Önceki arşiv |
| Eşikli sıralama ağı | 0,14055 | **%7,12** | Yeniden eğitim |
| Her zaman en düşük ağ puanı | 0,13769 | %9,00 | Yeniden eğitim |
| Önceki sinir ağı | 0,13707 | %9,42 | Önceki arşiv |

Aynı 629 pencere kullanıldı. Eşikli yaklaşımın avantajı az müdahaleyle sekiz seyirde hata azaltması. 08, 10 ve 11’de seçimler tamamen aynı kaldı. Ortalama hata bakımından eski sinir ağı önde. Eşikli ağın kazancı hız ve açısal hız kuralına karşı %3,94, doğrusal modele karşı %2,42. Hangi yöntemin kıyas alındığı belirtilmeli.

63/72 oranı yalnızca seçimin değiştiği pencereleri kapsar. Pencerelerin zaman içindeki bağımlılığı nedeniyle 629 kararı bağımsız deneme olarak saymıyoruz.

## 2 · Etiketler karışınca

Bir pencere içindeki paketlere ait hata etiketlerini kendi aralarında rastgele yer değiştirdik. Girdiler, zamanlar ve aynı pencerenin hata dağılımı korundu. Bir pencerenin karıştırılmış sırası, ilgili tekrarın bütün iç ve dış bölmelerinde aynı kaldı. Her pencerenin sıralanmış etiket dizisi karıştırma öncesiyle eşleşti. 20 tekrarda değerlendirmeye giren 53.740 paket etiketinin 41.319’u (%76,89) farklı değer aldı. Bazı paketler rastgele kendi yerlerine dönebilir. Beş eğitim tohumu, ağ yapısı, eşik listesi ve seçim kuralı sabit. Her tekrarda ağı yeniden eğittik ve eşiği baştan seçtik.

| Puanlama | Gerçek etiket | 20 karıştırmada en düşük | Ortanca | En yüksek | Gerçeğe ulaşan tekrar |
|---|---:|---:|---:|---:|---:|
| Eşikli, tekrarın etiketleri | %7,12 | −%1,15 | %0,00 | %1,37 | 0/20 |
| Eşiksiz, tekrarın etiketleri | %9,00 | −%4,62 | %0,72 | %4,64 | 0/20 |
| Eşikli, özgün değerlendirme etiketleri | %7,12 | −%2,08 | %0,00 | %0,26 | 0/20 |
| Eşiksiz, özgün değerlendirme etiketleri | %9,00 | −%18,46 | −%10,42 | −%2,98 | 0/20 |

İlk satır [önceden yazılan plandaki](plan.md) ana istatistik. İki yöntem ve iç eşik seçimi her tekrarda o tekrarın etiketleriyle puanlandı. Son iki satırda aynı ağ ve eşikler korunarak ayrılan seyirlerdeki seçimler ayrıca özgün etiketlerle değerlendirildi. Deney sayısı her satırda aynı. Bu satırlar ayrı doğrulamalar sayılmaz.

**Sınır.** Tek yönlü karşılaştırma, gerçeğe ulaşan veya onu geçen tekrar sayısına bir ekleyip 21’e bölüyor. Ana sonuç 1/21 ≈ 0,0476. Yirmi karıştırmayla ayırt edilebilen en küçük oran 1/21. Paketin sırası ile hata arasında zaman bağımlılığı bulunabilir ve bu durum etiketlerin yer değiştirilebilirliği varsayımını etkiler. Üstelik yöntem bu kayıtlar incelendikten sonra geliştirilmişti. Sonucu kesin genelleme kanıtı olarak kullanmıyoruz.

20 karıştırmanın 10’unda eşik uygulandıktan sonra en düşük hız kuralının tek bir seçimi bile değişmedi. Bu nedenle eşiksiz sonuç da gösterildi.

## 3 · Referans zamanı ve veri ayrımı

DVL paketi sabit tutuldu. Yalnız puanlamada kullanılan referans zamanını kaydırdık. Artı işareti daha geç bir referans anlamına geliyor. Bütün 629 pencerede tüm ofsetler için geçerli referans vardı. İki referans örneği arası 200 ms’yi aştığında aradeğerleme yapılmıyor. Sıfır kaymasında 2.687 paket etiketi paketlenmiş değerlerle denetlendi.

| Referans kayması | Eşikli ağın kazancı | Eşiksiz ağın kazancı |
|---|---:|---:|
| −200 ms | %6,41 | %8,35 |
| −100 ms | %6,61 | %8,60 |
| −50 ms | %6,83 | %8,76 |
| 0 ms | %7,12 | %9,00 |
| +50 ms | %7,25 | %9,30 |
| +100 ms | %7,32 | %9,68 |
| +200 ms | %7,36 | %9,73 |

06–09’un 1.714 paketinde taranan dokuz ofset içinde en düşük ortalama hata 0 ms’de çıktı. +25 ms ile fark yaklaşık 0,000004. Ofsetin kesin değeri bu taramayla tespit edilemez. Karşılaştırmanın yönü denenen dokuz kaymada da korundu. Pencere sonundaki tek referansa bakmak ise farklı bir sorudur. Önceki sürümde yöntemin sıralaması o değerlendirmede değişebiliyordu.

**Sızıntı kontrolleri**

- Ham dizilerin özetleri, [DMIAN kaynak sürümüne](https://huggingface.co/datasets/matkodu/dmian-dataset/tree/2b26499bfd121d593760a967046e34332720411d) ait kayıtlı SHA-256 değerleriyle karşılaştırıldı. Ham kayıt ve konum ek dosyalarda bulunmuyor. [Atıf ve lisans](../../../NOTICE.md).
- Eğitim havuzundaki 3.121 tamamlanmış pencereden tek paketli sekizi ikili sıralama eğitimine girmedi. Kalan 3.113 pencere 13.417 paket içeriyor. Her dış turda yalnız diğer 10 seyir eğitime katıldı. Puanlama için 5 saniye aralıklı alt küme kullanıldı. Dış seyrin hiçbir penceresi o turun eğitim veya eşik seçiminde kullanılmadı.
- Her seferinde iki seyir dışarıda bırakılarak 55 iç model grubu kuruldu. Ölçekler yalnız dokuz eğitim seyrinden hesaplandı. Bir çiftin iki yönünde aynı ağırlıklar kullanılabiliyor. Bir dış seyir için eşik seçilirken yalnız diğer iç seyrin sonuçları kullanıldı. Adaylar 0, 0,025, 0,05, 0,10 ve 0,20 puan farkı ile hiç müdahale etmemek. [Önceki eşik kuralı](../../plan13b.md).
- Her tekrarda 66 eğitim grubu × 5 tohum = 330 eğitim yapıldı. Bir gerçek ve 20 karıştırılmış tekrarın toplamı **6.930 model eğitimi**. Gerçek tekrarda [V1.3 arşivindeki](../../denetim13/README.md) 550 iç doğrulama puanı, 11 dış eşik ve 629 paket seçimi yeniden üretildi.
- 11 seyrin kayıt zamanları çakışmadı. Hız vektörleri ile jiroskop RMS dizilerinin seyirler arasında birebir aynı olduğu pencere bulunmadı. Benzer manevralar aynı tekneden geldiği için dinamik bağımlılık sürebilir.
- İç içe değerlendirmede zaman sırası korunmuyor. Bir dış seyir için daha sonraki tarihli diğer seyirler eğitimde bulunabilir. Kaynağın 01–05 test bölümü burada geliştirme amacıyla kullanıldı. 12–13 bu kontrolde hiç çalıştırılmadı.

## 4 · Tekrar çalıştırma

Takım klasöründeki dosya ve hesap kontrolleri NumPy ve ONNX Runtime ile çevrimdışı çalışır. Bu adım ham kayıt veya PyTorch gerektirmez.

```bash
python3 -B -m unittest discover -s tests -p 'test_doppler16.py'
python3 -B -m training.check_doppler16
```

Tam yeniden eğitimde Python 3.12.14, NumPy 1.26.4 ve PyTorch 2.13.0 CPU kullanıldı. Kaynaklardan üretmek için çalışma kopyasında ham dosyaların run/dmian altında, doğrulama özetlerinin docs altında bulunması gerekiyor. Gerekirse projenin training.fetch11 modülünün prior ve fit seçenekleri bunları indirir. Önbellek başka bir çalışma kopyasındaysa ilk iki komuta o kopyanın takım klasörünü `--store` ile belirtin. Eğitim çıktısı için boş bir klasör seçin. Farklı platformlarda sayısal eşitlik denetimi başarısız olabilir.

```bash
python3 -B -m training.doppler16
python3 -B -m training.doppler16_report
python3 -B -m training.check_doppler16 --folder run/doppler16-report
```

[Tekrarlar](permutations.csv) · [Seyirler](voyages.csv) · [Saat duyarlılığı](clock.csv) · [Özet ve bölme listeleri](summary.json)

CSV’de trial=0 gerçek etiketli koşu, 1–20 karıştırmalardır. nested_gain ve rank_gain alanları ilgili tekrarın etiketleriyle hesaplandı. actual önekli alanlar aynı kararların gerçek etiketlerle hesabıdır. Yüzde kazanç = 100 × (1 − yöntem ortalama hatası / en düşük hız kuralının ortalama hatası).
