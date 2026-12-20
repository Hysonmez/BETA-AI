# İki örnek hazırlık payıyla teyit modeli

**Geliştirme kontrolünde 1.195 farklı hedefe onay çıktı ve üçünün hareketi sınırı aştı.** Hızlı hareket kesitlerinde yalnız 15 farklı hedefe onay çıktı. Bunların biri hatalıydı. Aynı ölçümlerin örtüşen isteklerde tekrarlanması hata oranını değiştirir. Aşağıdaki tabloda iki sayımı da verdik.

Bu ağ ilk karardan sonra sekiz ek IMU okuması ister. Son gözlem ile hedefin ilk örneği arasında yalnız iki okunmamış örnek kalır. Bu özellik ancak cihazın hazırlanma süresi ve hedefin başlama anı ayrıca denetlenebiliyorsa kullanılabilir. Ana kararın on örneklik hazırlık süresini karşılamaz.

## Tam olarak neyi tahmin ediyoruz?

Girdi 100 Hz nominal hızda, son 200 satırda jiroskop XYZ (°/s) ve ivme XYZ (m/s²). İlk adımda satırlar 8–207, kullanılmayanlar 208–209 ve hedef 210–219. Son adımda 88–287, 288–289 ve 290–299. Her hedef on tane üç eksenli açısal hız vektörü içerir. Sınır, kare normlarının ortalamasının karekökü için 1,50 °/s. İlk gözlem ile ilk hedef arasında on ham örnek bırakılan [ayrı deney](../refine/README.md) ve bu model farklı zaman kısıtlarına sahiptir.

[Model](../../../model/v110/ready/ready.onnx) tek ONNX Runtime CPU oturumunda bütün özellikleri ve her biri 85.839 parametreli üç ağı çalıştırır. Bir ağda 12 uzak blok ortalaması, 16 yakın yarım blok ortalaması, 16 yerel eğim ve son beş ham okuma kullanılır. Ölçek ve ivme merkezi yalnız tamamlanan geçmişten çıkarılır. Eğitimde logaritmik hız dağılımı, üst kantil, uygunluk olasılığı ve üçer örnekten oluşan dört yardımcı hız vektörü öğrenilir. Hedefler çıkarımda kullanılmaz. [ONNX karşılaştırması](export.json) 123 geliştirme penceresinde PyTorch çıktısına göre her iki hız tahmininde de en çok 0,000012 °/s fark gösterdi.

[Çıkarım kodu](../../../src/ready110.py) bir sözlük döndürür. `mu` merkez, `upper` üst tahmin ve `prob` sınır altında kalma olasılığı tahminidir. Üst tahmin bir güvenlik garantisi taşımaz.

- `offer` için üst tahmin en çok 1,20 °/s ve olasılık en az 0,90 olmalıdır.
- `watch` için üst tahmin en çok 1,30 °/s ve olasılık en az 0,82 olmalıdır. Bütün olumlu `offer` kararları bu kümeye dahildir. İki sayı toplanamaz.
- Her iki sinyal de tek model adımının çıktısıdır. Saat sürekliliği, veri donması, hazırlanma süresi, iletişim gecikmesi ve 900 ms'lik istek sınırı ayrıca kontrol edilmelidir. Ağ bir donanımı harekete geçirmez.

## Eğitim ve ayar

1. DMIAN 06–09'un ilk %70'i, IMU1 saatinden belirlenen ortak sınırla üç IMU için kullanıldı. Üç cihazdan gelen eşzamanlı hareketler bağımsız seferler değildir. IMU1'in yaklaşık %70–75 arası eğitim turu seçimine, %75–90 ayara ve son %10'u kontrole ayrıldı. 10–11'in ilk %25'i geliştirme, %25–40 arası ayar, %40–50 arası kontrol. [CANOE takip kesitlerinden](../../v17/sources.json) üçü eğitim, diğer ikisinin ilk yarısı geliştirme, izleyen %30'u ayar ve son %20'si kontrol. Her pencere bütünüyle kendi bölümünde kalır. 139.905 eğitim ve 11.566 geliştirme penceresi örtüşür. Seçilen turlar [25](1111.json), [20](1112.json) ve [20](1113.json).
2. [İlk plan](plan.md) tek başlangıç kullandı. [İlk ayarda](calibration.json) hem hata hem destek hedeflerini karşılayan eşik bulunamadı. Yüksek hareket bölümünde 0,99 olasılık ve 1,50 üst tahmin koşuluyla yalnız iki farklı hedef seçiliyordu. İlk kod ve sonuç [arşivde](nominal/lock.sha256) saklandı.
3. Son kontrol dilimlerini açmadan [ikinci planı](phase-plan.md) tanımladık. Aynı eğitilmiş ağı aynı ayar parçalarında on ham başlangıçla sınadık. Başlangıçlar arasındaki olası tekrarları azaltmak için her on ham örnekte seçilen hedefler bir sayıldı. Aynı grupta tek hata bile varsa hata yazıldı. Üst tahmin için daha ihtiyatlı sınırlar da tarandı. [Seçim tablosunda](phases.json) yüksek harekette katı öneri sekiz farklı blokta sıfır hata, izleme 15 farklı blokta bir hata verdi. Bu sayılar eşik seçimine aittir.
4. [Kilit](lock.sha256) oluşturulduktan sonra kalan kontrol kesitlerine tek başlangıçla bakıldı. Kontrol sonuçlarıyla eşik değiştirilmedi. Bu çalışma 01–05, 12–13 veya CANOE test kesitlerinden etiket almadı. Aynı teknelerin farklı parçaları olduğu için bağımsız bir tekne deneyi sayılamaz.

## Geliştirme kontrolü

Her dokuz adımlık pencerede ilk olumlu aday seçilir. Sonraki istek bir adım öteden başlar. Süre koşulları ve canlı veri akışı bu model karşılaştırmasında ölçülmedi. Öneri ve hata sütunları **toplam / bunun içindeki yanlış sayısı** olarak verilir.

| Grup | İstek | Katı öneri / hata | Farklı hedef / hata | İzlenen farklı hedef / hata | V1.7 teyit ağı farklı hedef / hata |
|---|---:|---:|---:|---:|---:|
| DMIAN 06–09 | 1.875 | 75 / 9 | 15 / 1 | 23 / 3 | 18 / 0 |
| DMIAN 10–11 | 244 | 194 / 0 | 135 / 0 | 150 / 0 | 131 / 0 |
| CANOE | 3.934 | 3.222 / 18 | 1.045 / 2 | 1.370 / 6 | 334 / 3 |
| Toplam | 6.053 | 3.491 / 27 | 1.195 / 3 | 1.543 / 9 | 483 / 3 |

[Kontrol sonuçları](audit.json) yüksek hareket bölümünde aynı hatalı hedefin dokuz ayrı istekte seçildiğini gösteriyor. Farklı hedeflerde gözlenen hata %6,67. Wilson yöntemiyle hesaplanan yaklaşık %95 aralık %1,19–29,82. Komşu hedefler aynı fiziksel hareketi paylaşabildiği için bu aralık yalnız belirsizliğin boyutunu gösterir. Bütün gruplar birleştirildiğinde CANOE sayıca baskındır. 06–09'da katı öneri için hedeflenen hata düzeyi doğrulanamadı.

V1.7 sütunu yalnız eski modelin iki örnek hazırlıklı tahminini aynı adımlarda çalıştırır. V1.7'nin daha önceki geçici aday seçimi ve zaman filtresi yoktur. Eski model tüm 06–09 ile eğitildi ve 10–11'in ilk yarısını geliştirmede gördü. Bu nedenle iki ağın bu bölümlerdeki sıralaması genelleme kanıtı olamaz. Yeni ağ CANOE kontrol kesitinde daha fazla farklı hedefi daha az hatayla buldu.

Yerel CPU tek adım gecikmesi ortanca 0,058 ms, p95 0,073 ms, en uzun 0,324 ms. Bunlar `infer` çağrısının süresidir. Kart, sensör, iletişim ve cihazın hazır olma zamanı için ölçüm sağlamaz.

## Kontrol ve yeniden üretim

Takım klasöründe yalnız NumPy ve ONNX Runtime ile altı birim testi çalışır. Eğitim için PyTorch ve ONNX gerekir. Ham kaynakların hazırlama bilgileri [önceki deney](../refine/README.md) ve [kaynak bildiriminde](../../../NOTICE.md) yer alır. DMIAN IMU verileri Apache 2.0, CANOE verileri CC BY 4.0 koşullarıyla kullanıldı. Eğitim, ayar ve denetim kodu hareket ve göreli örnek sırasını kullanır. Konum ve mutlak saat model girdisi olamaz.

```sh
python3 -B -m unittest discover -s tests -p 'test_ready110.py'
python3 -B -m training.audit_ready110 DMIAN CANOE_TAKIP --out /tmp/ready-kontrol.json
```

Eğitim ve ayar dosyaları aynı ada yazılır. Bu nedenle aşağıdaki işlemler için ayrı bir deney kopyası kullanın. Kaynakların özetleri, yerel yazılım sürümleri ve rastgele başlangıçlar çıktı dosyalarını etkileyebilir. Arşiv doğrulama testi dağıtılan dosyaların özetiyle eşleşmeyi denetler.

```sh
python3 -B -m training.fit_ready110 DMIAN CANOE_TAKIP
python3 -B -m training.cal_ready110 DMIAN CANOE_TAKIP
python3 -B -m training.phase_ready110 DMIAN CANOE_TAKIP
python3 -B -m training.audit_ready110 DMIAN CANOE_TAKIP
```
