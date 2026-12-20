# MCRA çekirdeği

Eşit maliyetli BFS. Her izinli işlem 1 maliyetindedir. Bu çekirdek DAMA, ADG, Verify ve operatör arayüzü değildir. Micro F1 hesabına girmez.

Kod `src/recovery/` altındadır. Eski şekil denemesinin `src/goruntu.py`, `src/cikarim.py`, `src/uygulama.py` ve `src/degerlendir.py` dosyaları durur. Paket girişi `__init__.py` dosyasıdır. `init.py` Python paketini yüklemez.

## Durum

`AssemblyState` değiştirilemez. Anahtar, her parçanın montaj durumu ve görünürlüğüdür. Aynı anahtar ikinci kez genişletilmez.

Durumlar `FULL`, `PARTIAL`, `MISSING`, `UNKNOWN`. `UNKNOWN`, `FULL` veya `MISSING` sayılmaz. Kararda olmayan parça `UNKNOWN` kalır.

Bölge erişimi ve kapatma ayrı bir yazılır alan değildir. Erişim, reçetedeki `access_constraints` ile bloklayan parçanın durumundan hesaplanır. Bloklayan parça `MISSING` değilse bölge kapalıdır. `UNKNOWN` açık sayılmaz. Kapağın durumu, `cover_1` parçasının montaj durumudur.

## Graf

Düğüm bir durumdur. Kenar, reçetedeki bir işlemdir ve maliyeti 1'dir. Sözlük: `REMOVE`, `ACCESS`, `ADJUST`, `INSTALL`, `CLOSE`, `INSPECT`.

Kenar şu hallerde üretilmez:

- Parça veya bölge kimliği reçetede yoktur.
- Geçiş yoktur. `ACCESS` bu yüzden temsilî reçetede fiziksel değişiklik üretmez.
- `INSPECT` yeni kanıt almadığı için hiç kenar üretmez. `UNKNOWN` durumunu `FULL` yapmaz.
- Geçiş `UNKNOWN` içerir veya parçanın bugünkü durumu `from_state` ile aynı değildir.
- Ön koşul tutmaz.
- Bölge erişimi kapalıdır.
- `INSTALL` veya `CLOSE` için bağımlılık ya da sıradaki öncül `FULL` değildir.
- `CLOSE` için kapatma ön koşulu yoktur veya tutmaz.

Üretim reçetesinde bu listeler boştur. Kapı kapalıyken arama bu listeyi üretim planına çevirmez.

## Arama

`collections.deque` kullanılır. İlk ulaşılan hedef, eşit maliyette en kısa yoldur. Aynı uzunluktaki yollarda kenarlar `action`, `part_id`, `region_id` sırasında üretilir. İlk üretilen yol seçilir. Ziyaret kümesi döngüyü keser.

Başlangıç `Decision.parts` alanından okunur. Hedef, bulgulardan ve temsilî reçetenin öncüllerinden gelir:

- `E01` ve `E02` ilgili parçayı `FULL` ister.
- `E03`, öncülü eksikken `FULL` duran parça için reçetedeki sökme ve yeniden takma geçidini ister. Yalnız öncülü takmak sıra kanıtı değildir. Reçetede bu geçiş yoksa `PLAN_FOUND` üretilmez.
- `FULL` hedefi, bağımlılık ve sıra öncüllerini de `FULL` ister. Bu, henüz gerekmeyen sonraki parçayı `FULL` yapmaz.
- `E04` mekanik hedef eklemez ve `NOT_REQUIRED` üretmez. Kapatma doğrulanmış veya montaj tamamlanmış sayılmaz.
- Açık hata kodu, bulgu veya `UNKNOWN` parça varken `NOT_REQUIRED` üretilmez.
- Hedefte `PARTIAL` veya `UNKNOWN` yoktur. Hedef parçası `UNKNOWN` ise plan `PLAN_FOUND` olmaz.

`PLAN_FOUND` hedefin bulunduğu durumdur. `NOT_REQUIRED` yalnız hata ve belirsizlik yokken, başlangıç zaten hedeftedir. `NO_VALID_PLAN` ile `neden=ulasilamaz`, arama bitmiş ve hedefe çıkış yoktur. `ARAMA_SINIRI` düğüm bütçesinin dolmasıdır. Bu, çözümün olmadığı kanıtı değildir. `recovery_govdesi` bu sonuç için mesaj üretmez. Şemada dördüncü durum yoktur ve `NO_VALID_PLAN` bu bütçe için kullanılmaz.

`recovery_govdesi` yalnız şema alanlarını kurar. Oturumun tamamını, Verify adımını ve ekranı kurmaz. `cost_model` `UNIFORM_BFS` kalır. Adımlar 1'den başlar. `operation_count` adım sayısına eşittir. Her adımda `part_id` veya `region_id` vardır. Entegrasyon `docs/RECOVER.md` içindedir.

## Üretim kapısı

`uretim_kapisi_acik`, `docs/mechanical_recipe.md` içindeki kapının çalışma kopyasıdır. Doğrulanmamış üretim reçetesi ve temsilî reçete, `ortam="production"` iken `PLAN_FOUND` üretmez. Temsilî arama yalnız `ortam="test"` ve `tests/fixtures/assembly_recipe_mock.json` ile açılır. Sonuç `temsil` taşır. Bu bir yarışma skoru değildir. Toleranslar null bırakılmıştır.

## Karmaşıklık

`n` parça ve sabit bir görünürlük deseni için ulaşılabilir montaj kombinasyonu en çok `4^n` tanedir. İşlem sayısı `d` ise süre `O(4^n * d)`, bellek `O(4^n)` dir. Görünürlük kenarla değişmediği için arama tek desenin içindedir.

Bu sınır, her kenarın maliyetinin 1 olmasına bağlıdır. Dijkstra, A* veya ağırlıklı maliyet yoktur. Süre milisaniye cinsinden ölçülmedi. O1 üzerinde FPS, gecikme veya RAM ölçümü yoktur.

## Temsilî örnekler

Aşağıdakiler ölçülmüş montaj değildir.

Eksik pul, mil ve rulman `FULL`, diğerleri `MISSING`: tek adım `INSTALL washer_1`. Segman ve kapak `MISSING` kalır.

Kısmi rulman ve `E02`: tek adım `ADJUST bearing_1`. Pul `MISSING` kalır.

Dondurulmuş `examples/decision.json` ile temsilî reçete: `ADJUST bearing_1`, sonra `INSTALL washer_1`. Kapak `MISSING` kalır. Kapama adımı yoktur. İki adım, örneğin Recovery dosyasındaki işlem sırasıyla aynı biçimdedir. Bu eşleşme skor değildir.

Kapak `FULL` iken pulu sökmek: kenar yoktur, sonuç `ulasilamaz`.

Mil takıp pulu sökmek iki eşit yol arasındadır. Seçilen sıra `INSTALL shaft_1`, sonra `REMOVE washer_1` olur.

Pul `FULL`, rulman `MISSING` ve bulgu `E03` iken temsilî reçetedeki geçitler `INSTALL bearing_1`, `REMOVE washer_1`, `INSTALL washer_1` sırasını verir. Yalnız rulmanı takmak kanıt sayılmaz. Segman `FULL` ve pul `MISSING` iken segmanı söken bir geçiş yoktur. Bu `E03` için `PLAN_FOUND` üretilmez.

## Denetim

Takım klasöründen:

```bash
py -3 tests/test_state_graph.py
py -3 tests/test_mcra.py
py -3 tests/test_recover.py
py -3 tests/test_assembly_recipe.py
py -3 tests/test_contracts.py
```

Reçete kapısı `docs/mechanical_recipe.md` içindedir. Arama bu kapıyı değiştirmez.
