# H2OmniX · Daha sık kontrol daha çok erken öneri sağlıyor mu?

**Hayır.** Bilinen 173 isteğin her birinde olası başlangıç sayısını 9’dan 81’e çıkardık. Süre ve hareket sınırını birlikte sağlayan en az bir hedefi olan istek sayısı 19’dan 20’ye çıktı. Önceden güvenle işaretleyebildiğimiz istek sayısı birde kaldı. Bu araştırma seçeneğini ana dokuz adımlı yöntemin yerine önermiyoruz.

## İlk öneri kesinleşince arama durur

[Deney planına](plan.md) göre son 80 jiroskop örneğini gören hızlı ağ ile son 200 örneği 20 blok halinde gören V1.7 aynı hedefi değerlendirdi. Hızlı ağda en az %90 uygunluk olasılığı, en çok 1,50 °/s üst tahmin ve V1.7’de en çok 1,50 °/s nokta tahmini aradık. Tekne adı, konum, gerçekleşen hareket ve gelecek saatler [karar koduna](../../../src/slide110.py) girmedi. Bu deney V1.9'un karışım ve geçmiş denetimlerini içermez.

| Deney | İsabet | Hareket aşımı | Geç | Çekimser |
|---|---:|---:|---:|---:|
| Aynı kural, yalnız 9 aday | 1 | 0 | 0 | 172 |
| Her örnekte iki model, 81 aday | 1 | 0 | 0 | 172 |
| Yalnız hızlı ağ, %90 ve üst sınır | 1 | 1 | 0 | 171 |
| İki model ve ayrıca %98 onay | 0 | 0 | 0 | 173 |
| İki ardışık adayda uzlaşma | 1 | 0 | 0 | 172 |
| Kayıt saatiyle her 10 ms’de sorgu | 1 | 0 | 0 | 172 |

**Tek isabet DMIAN-03, istek 169.** İlk olumlu karar 1709. örnekte geldi. Sonraki 10 okuma hazırlığa ayrıldı. 1720–1729 arası ölçülen RMS 0,816 °/s, ilk hedeften itibaren ek bekleme 109,872 ms. Karar verisinin son zaman damgasıyla hedef başlangıcı arasında 135,112 ms vardı. Bu aralık işlemci süresi düşülmeden hesaplandı. Kayıt saatiyle tam 10 ms aralıklarla yapılan sorguda aynı hedefe 128,946 ms kaldı.

Düzensiz örneklemede 10 okuma nominal 100 ms eder. İsabette ilk ve son okuma arasında 72,501 ms geçti. Karar okumasından hedef sonuna kadarki en uzun örnek aralığı 38,818 ms idi. Ek denetimde başlangıçtan tam 100 ms boyunca her ölçümü bir sonrakine kadar sabit kabul ederek süre ağırlıklı RMS hesapladık. Sonuç 0,795 °/s. Karar değişmedi.

**Yeni fırsat DMIAN-03, istek 919.** 73–77 arasındaki beş ek konum uygundu. Hızlı ağın bu hedeflerde en yüksek uygunluk olasılığı %46,3 oldu. Buna karşılık istek 969’da tek başına hızlı ağın önerdiği hedefte hareket 1,745 °/s çıktı. V1.7 tahmini 3,201 °/s olduğundan bu öneriyi engelledi. [Tüm isteklerde](requests.csv) geçerli hedefler ve o hedeflerdeki en iyi tahminler yalnız hata analizi için hesaplandı.

## Başlangıç saati değiştiğinde

10 okumada bir değerlendirme yapıp başlangıcı 0–9 okuma kaydırınca yalnız 0–3 konumlarında öneri çıktı. Dördü de aynı olayın üst üste binen parçalarıdır. Her yeni örnekte değerlendirmeyi ilk 0–9 okuma kadar geciktirmek ise tek öneriyi değiştirmedi.

**Ayrı duyarlılık deneyi.** Aynı beş seyirde tüm tam pencereleri sırasıyla başlangıç kabul ettik. Her 500 okumada bir istek olan 500 farklı başlangıç dizisi, toplam 84.005 örtüşen istek üretti.

| Girdi | İsabet | Aşım | Farklı hedef | Farklı hatalı hedef | Hatalı örtüşme kümesi |
|---|---:|---:|---:|---:|---:|
| Kaydedilen örnekler | 352 | 91 | 39 | 8 | 2 |
| Yalnız hızlı ağ geçmişini düzenli örnekleme | 685 | 65 | 55 | 11 | 5 |

Bir hedef, seyir ve başlangıç örneği ile tanımlıdır. Ortak en az bir okumaya sahip hedefleri zincirleme grupladık. İlk satırdaki 443 öneri beş kümeye ait. İkinci satırda son 790 ms'yi yalnız geçmiş ölçümleri kullanarak doğrusal ara değerledik. Hedeflere dokunmadık. Hata sayısı düştü ancak farklı hatalı hedef sayısı arttı. Tam 100 ms süre ağırlıklı denetimde bu ikinci satırdaki isabet sayısı 603 oldu. Her iki ek deney de aynı beş kayıttan gelir ve bağımsız doğrulama sağlamaz.

[Ham veriyle 500 başlangıç](phases.csv) · [Tekil hedefler](targets.csv) · [Ara değerlemeyle 500 başlangıç](regular-phases.csv) · [Ara değerlenmiş girdinin hedefleri](regular-targets.csv) · [Öneriler](calls.csv) · [Özet ve dosya kimlikleri](summary.json)

## Tekrar üretim

Takım klasöründe aşağıdaki komutlar CPU üzerinde kayıtları tekrar işler. İlk komutun süreleri çalıştırdığınız makineye aittir. Kartta canlı uygulama veya başka bir sensörün ölçüm kalitesinde artış sınanmadı.

```sh
python3 -B -m training.slide110 --out run/slide110 --profile
python3 -B -m unittest discover -s tests -p test_slide110.py
```
