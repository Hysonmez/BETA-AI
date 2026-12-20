# Entegrasyon test planı

Bu plan senaryoları ayırır. Temsilî satırlar örnek reçete ve örnek mesajla, `representative` modunda çalışabilir. Fiziksel satırlar kart, kamera ve gerçek montaj ister. Fiziksel sonuç bu belgede yoktur.

Üretim modu model, kamera, görüntü modülü, karar motoru veya doğrulanmış reçete eksikse durur. Observation ve Decision uydurulmaz. `expected.json` dört çalışma mesajına ve karar motoruna girmez. `PLAN_FOUND` uygulanmış düzeltme değildir.

## Doğru montaj

- **Tür:** Temsilî örnek yazılabilir. Fiziksel sonuç yoktur.
- **Ön koşul:** Beş parça `VISIBLE` ve reçetedeki sırayla `FULL`. Karar motoru Decision üretir. Üretim iddiası için reçete doğrulanmış olmalıdır.
- **Giriş:** Aynı `session_id` ve `decision_point_id`. `error_codes` boş küme.
- **İşlem:** Kayıt şemadan geçer. Recover hedefi hata yoksa `NOT_REQUIRED` olur.
- **Beklenen davranış:** E01–E04 yazılmaz. Verify açık hata olmadığı için kapanışı başarıya çevirmez.
- **Başarı kriteri:** Boş hata kümesi şemaya uyar ve Micro F1 hesabında o nokta için yanlış alarm üretmez.
- **Kanıt:** Temsilî Decision ve Recovery JSON. Fiziksel kare ve kart kaydı henüz yoktur.

## E01 — Eksik parça

- **Tür:** Temsilî sözleşme örneği yazılabilir. Fiziksel sonuç yoktur.
- **Ön koşul:** Pul veya segman için kutu yoksa parça eksik sayılmaz. Eksiklik ancak görünürlük `VISIBLE` ve karar durumu `MISSING` ise E01 olur.
- **Giriş:** `washer_1` veya `circlip_1`. Diğer parçalar reçeteyle tutarlıdır.
- **İşlem:** Karar motoru E01 yazar. A ve B deneyleri E01'i kendi evreninde sayabilir.
- **Beklenen davranış:** `error_codes` ile `findings` aynı kod kümesini taşır. MCRA eksik parça için `INSTALL` yolunu, bölge kapalıysa önce erişim yolunu arar.
- **Başarı kriteri:** E01 varken boş küme yazılmaz. Görülmeyen parça E01 yapılmaz.
- **Kanıt:** Temsilî Decision. Fiziksel görüntü yoktur. Jüri `sonuc.json` V19 kutu F1 yazar; bu senaryoyu ölçmez.

## E02 — Yanlış yerleşim ve tolerans ihlali

- **Tür:** Temsilî ölçüsüz durum yazılabilir. Fiziksel sonuç yoktur.
- **Ön koşul:** E02 bir YOLO sınıfı değildir. `gap_mm` yalnız doğrulanmış kalibrasyon ve `VISIBLE` rulman için dolu olabilir. Üretim reçetesinde tolerans null'dur.
- **Giriş:** `bearing_1`, `gap_mm` ve reçetedeki `measure` alanı.
- **İşlem:** Tolerans ve karşılaştırıcı doğrulanmadan E02 başarısı veya ihlali yazılmaz. B deneyi E02'yi ancak bu ölçü varsa evrenine alır.
- **Beklenen davranış:** Kalibrasyon yokken `gap_mm` null kalır. Null ölçü, milimetre ihlali diye yazılmaz.
- **Başarı kriteri:** Uydurulmuş milimetre yoktur. Doğrulanmamış reçeteyle üretim E02 kararı yoktur.
- **Kanıt:** `configs/assembly_recipe.json` içinde null tolerans. Fiziksel kumpas karşılaştırması yoktur.

## E03 — Montaj sırası ihlali

- **Tür:** Temsilî reçete bağımlılığı test edilebilir. Fiziksel sonuç yoktur.
- **Ön koşul:** Karar motoru ADG ile sırayı okur. Bu depoda karar algoritması bağlı değildir.
- **Giriş:** Öncülü `FULL` olmayan bir parçanın `FULL` veya `INSTALL` talebi.
- **İşlem:** MCRA, bağımlılık veya sıradaki öncül `FULL` değilse `INSTALL` kenarı üretmez.
- **Beklenen davranış:** E03 kodu karar motorundan gelir. Kurtarma, öncül tamamlanmadan sonraki parçayı yerleştirmez.
- **Başarı kriteri:** Sıra ihlali varken `NOT_REQUIRED` yazılmaz.
- **Kanıt:** Temsilî reçete ve MCRA testleri. Fiziksel sıra kaydı yoktur.

## E04 — Yetersiz kanıtla kapatma

- **Tür:** Temsilî Verify senaryosu yazılabilir. Fiziksel sonuç yoktur.
- **Ön koşul:** Kapak kutusu `CLOSE` olayı değildir. Kapatma, doğrulama kanıtı olmadan başarı değildir.
- **Giriş:** `CLOSE` olayı veya `cover_1` kapanışı. E01–E03 açık olabilir.
- **İşlem:** Recover açık hata veya çözülmemiş `UNKNOWN` varken başarı yazmaz. Verify, plandan sonra daha yeni gözlem ve karar gelmeden sonuç yazmaz.
- **Beklenen davranış:** E04, hata kümesinde durur. Açık hatayla kapanış başarısı yoktur.
- **Başarı kriteri:** `error_codes` içindeki E04, Verify tarafından silinmez.
- **Kanıt:** `docs/VERIFY.md` ve temsilî Verify testleri. Fiziksel kapanış kaydı yoktur.

## Belirsiz ve örtülmüş parça

- **Tür:** Temsilî Observation ve Decision kuralı. Fiziksel sonuç yoktur.
- **Ön koşul:** Görünürlük `OCCLUDED` veya `UNKNOWN` ise montaj durumu yalnız `UNKNOWN` olabilir. `UNKNOWN`, `FULL` veya `MISSING` sayılmaz.
- **Giriş:** Kutusu olmayan, tekrarlanan veya geçersiz kutulu parça.
- **İşlem:** Görüntü uyarlaması bu parçayı `UNKNOWN` yapar ve kutu yazmaz. Karar motoru eksik diye E01 üretmez.
- **Beklenen davranış:** `gap_mm` null kalır. MCRA bu durumu kanıtsız `INSPECT` ile `FULL` yapmaz.
- **Başarı kriteri:** Belirsiz parça kesin yokluk değildir.
- **Kanıt:** Görüntü uyarlama testleri. Fiziksel örtme çekimi yoktur.

## MCRA düzeltme planı

- **Tür:** Temsilî. Fiziksel uygulama yoktur.
- **Ön koşul:** Üretim kapısı kapalıysa arama üretim planına dönüşmez. Her izinli işlem 1 maliyetindedir.
- **Giriş:** Şemaya uyan Decision ve `role` değeri `representative` olan reçete. Ortam `test`.
- **İşlem:** Eşit maliyetli BFS hedef durumları arar. `INSPECT` kenar üretmez.
- **Beklenen davranış:** Plan bulunursa durum `PLAN_FOUND` olur. Bu durum uygulanmış düzeltme değildir. Micro F1 hesabına girmez.
- **Başarı kriteri:** Bulunan adımlar reçetedeki geçişle yeniden oynatılır. Koşulsuz `CLOSE` kabul edilmez.
- **Kanıt:** `tests/test_mcra.py` ve `tests/test_recover.py`. Fiziksel söküm kaydı yoktur.

## Recover işlem sırası

- **Tür:** Temsilî. Fiziksel sonuç yoktur.
- **Ön koşul:** Decision, hata kodları ve bulgular aynı kümeyi taşır.
- **Giriş:** `kurtar(recete, karar, ortam="test")`.
- **İşlem:** Şema doğrulaması, üretim kapısı, bulgular, başlangıç durumu, hedefler, BFS ve adımların yeniden oynatılması.
- **Beklenen davranış:** `session_id` ve `decision_point_id` Decision ile aynıdır. Durum `PLAN_FOUND`, `NO_VALID_PLAN` veya `NOT_REQUIRED` olur.
- **Başarı kriteri:** Yeni şema alanı yoktur. Üretim reçetesi doğrulanmadan mesaj üretilmez.
- **Kanıt:** `docs/RECOVER.md` ve temsilî kurtarma testleri.

## Verify

- **Tür:** Temsilî üç durum yazılabilir. Fiziksel sonuç yoktur.
- **Ön koşul:** Recovery mesajı vardır. Yeni gözlem ve yeni karar, planın zamanından sonradır.
- **Giriş:** Başarılı kanıt, çelişen kanıt veya eksik kanıt.
- **İşlem:** `dogrula_plani` yeni kayıt gelmeden doğrulama yazmaz.
- **Beklenen davranış:** Kanıt hedefe uyarsa doğrulama yazılır. Çelişki başarısızdır. Eksik veya daha eski kayıt doğrulanamamış kalır. Açık hatayla başarı yoktur.
- **Başarı kriteri:** Doğrulanmamış toleransla E02 başarısı yoktur. Verify, Micro F1 gövdesine eklenmez.
- **Kanıt:** `tests/test_verify.py`. Fiziksel ikinci çekim yoktur.

## Oturum ve zaman sırası

- **Tür:** Temsilî. Fiziksel saat kaydı yoktur.
- **Ön koşul:** Aynı oturum ve aynı karar noktası. Zaman damgası geriye gidemez.
- **Giriş:** İki Observation veya Decision. İkincinin `timestamp_ms` değeri birinciden küçük veya eşittir. Farklı karar noktasında eşit zaman da geçersizdir.
- **İşlem:** Oturum katmanı kaydı reddeder.
- **Beklenen davranış:** Geriye giden zaman mesaj üretmez. Farklı oturum kimliği birleştirilmez.
- **Başarı kriteri:** Kabul edilen kayıt artan zaman sırasındadır.
- **Kanıt:** Uygulama hattı testleri. Kart saati ölçülmedi.

## Kamera bağlantısının kesilmesi

- **Tür:** Kapı temsilîdir. Fiziksel koparma yoktur.
- **Ön koşul:** `src/edge/camera.py` akış açmaz. `gstreamer_acildi` false kalır.
- **Giriş:** Kamera ayarı veya kesilmiş cihaz.
- **İşlem:** `akis_ac` `kamera_acilmadi` üretir. Üretim hattı `kamera_yok` ile durur.
- **Beklenen davranış:** Kare uydurulmaz. Son görüntü yeni Observation yapılmaz.
- **Başarı kriteri:** `kare` alanı null kalır.
- **Kanıt:** `tests/test_edge.py`. Bağlı kamera ve koparma deneyi yoktur.

## Model veya karar motorunun bulunmaması

- **Tür:** Temsilî kapı. Fiziksel model dosyası bu depoda yoktur.
- **Ön koşul:** `configs/edge_config.json` içinde model yolu null. `KararBaglanti` algoritma içermez.
- **Giriş:** Üretim `isle` çağrısı veya model yolu olmayan çıkarım isteği.
- **İşlem:** Model kapısı `model_yok` verir. Karar kapısı `karar_motoru_yok` verir.
- **Beklenen davranış:** Üretim durur. Observation ve Decision üretilmez. `cikarim_yapildi` false kalır.
- **Başarı kriteri:** Eksik modül sessizce doğru montaj yazmaz.
- **Kanıt:** Uygulama ve kenar testleri.

## O1 üzerinde çevrimdışı çalışma

- **Tür:** Fiziksel. Bu makinede yapılmadı.
- **Ön koşul:** OS Minimal v2026.1, `t3-gem-o1-edgeai` 11.0, overlay ve `/opt/t3-edgeai-env`. Kurulumdan sonra ağ kapalıdır. Pip ONNX Runtime kurulmaz.
- **Giriş:** `docs/O1_TEST.md` içindeki kayıt komutları.
- **İşlem:** `sistemi_hazirla()` kaydı saklanır. `degerlendir.sh` henüz V1.3 hattına bağlı değildir.
- **Beklenen davranış:** `tidl_dogrulandi` bu kodda false kalır. `metrik` null kalır. Sağlayıcı adının görünmesi hızlandırma değildir.
- **Başarı kriteri:** İnternetsiz kayıt, ağ açıkken alınan kapı değerleriyle aynı eksikleri taşır. FPS ve P95 uydurulmaz.
- **Kanıt:** Kart kaydı yoktur. Geliştirme makinesindeki kapı çıktısı kart sonucu değildir.

## A–B–C–D bilimsel değerlendirme

- **Tür:** Temsilî metrik testi vardır. Resmî jüri sonucu yoktur.
- **Ön koşul:** Dört deney aynı karar noktalarını kullanır. Evren E01–E04'tür. A yalnız E01, B yalnız E01 ve E02 üretebilir. C ve D dört kodu karar motorundan bekler.
- **Giriş:** Etiket `expected.json` yalnız değerlendirme klasöründe okunur. Karar paketine hata kodu konmaz.
- **İşlem:** Micro F1 gövdesi `2TP / (2TP + FP + FN)` şeklindedir. Resmî `sonuc.json` gövdesi D deneyinin değeridir.
- **Beklenen davranış:** Payda sıfırsa gövde yazılmaz. MCRA ve Verify `rapor.json` içinde kalır. Bağımsız set, model veya karar motoru yoksa çalıştırıcı `sonuc.json` bırakmaz.
- **Başarı kriteri:** A–D paydaları karıştırılmaz. Eski kare/daire seti V1.3 skoru değildir.
- **Kanıt:** `tests/test_metrics.py` ve `tests/test_evaluation.py`. Karar noktası Micro F1 için `sonuc.json` yoktur. Jüri `sonuc.json` V19 kutu F1'dir ve bu deneyin yerine geçmez.

## Operatör ekranının güncellenmesi

- **Tür:** Temsilî yerel sunucu. Fiziksel canlı yayın yoktur.
- **Ön koşul:** `py -3 src/ui_server.py --kayit kayitlar` yalnız `127.0.0.1` üzerinde dinler. Varsayılan kapı 8765'tir.
- **Giriş:** `oturum/karar_noktasi/` altındaki dört JSON kayıt.
- **İşlem:** Ekran kayıtları okur. `expected.json` sunulmaz. Eski kayıt eşiği 120 saniyedir.
- **Beklenen davranış:** `PLAN_FOUND` uygulanmış düzeltme olarak görünmez. Kamera ve model oturumu açılmaz. Kayıt yoksa bağlantı uyarısı boş başarı yazmaz.
- **Başarı kriteri:** Ekrandaki kodlar dosyadaki Decision ile aynıdır.
- **Kanıt:** `tests/test_ui_live.py`. Kart ekranı ve düzenek videosu yoktur.
