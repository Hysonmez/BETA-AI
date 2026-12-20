# A–D değerlendirme protokolü

V1.3 ekip kararı, 13 Aralık 2026. Mesaj alanları [DATA_CONTRACT.md](DATA_CONTRACT.md) içindedir.

## Ana metrik

Karar noktası bazlı Micro F1. Her etiketli karar noktasında E01, E02, E03 ve E04 ayrı ayrı var ya da yok sayılır. TP, FP ve FN bütün noktalar ve kodlar üzerinden toplanır.

F1 = 2TP / (2TP + FP + FN)

Beklenen küme yalnız puanlamada, `expected.json` içinden okunur. Aynı oturumun kareleri eğitim, doğrulama ve test kümelerine bölünmez.

## Deneyler

Aynı bağımsız oturumlar ve aynı karar noktaları kullanılır.

| Deney | producer | İzinli kodlar | Kural |
| --- | --- | --- | --- |
| A | `yolo` | E01 | Görünür ve beklenen bölgede eksik parça |
| B | `yolo_opencv` | E01, E02 | A ve kalibre edilmiş ROI boşluğu |
| C | `decision_engine` | E01–E04 | B, ADG ve DAMA. Örtülü parça UNKNOWN'dur, E01 değildir |
| D | `decision_engine` | E01–E04 | C ile aynı hata mantığı. Recovery ve Verification eklenir |
| Canlı | `decision_engine` | E01–E04 | `experiment` null |

C ve D aynı F1 değerini üretebilir. D'nin farkı F1 dışındadır.

## F1 dışındaki metrikler

Precision, recall, kod bazlı F1, geçerli plan oranı, işlem tasarrufu, Verify başarı oranı, FPS, P95 gecikme ve RAM. İşlem tasarrufu, planın `operation_count` değeri ile test etiketindeki referans işlem sayısından puanlama sırasında hesaplanır. Referans sayı Recovery mesajına yazılmaz.

FPS, P95 ve RAM O1 üzerinde ölçülür ve kabul raporuna yazılır. Sabit sayısal eşik zorunlu kabul kapısı değildir.

Fiziksel kayıt kameradan gelir. Sentetik kayıt temsilî veya Blender oturumudur ve resmî skora girmez. O1 kaydı kartta, kurulum bittikten sonra internetsiz alınır. Bu üç sayının aynı tabloda birleşmesi bir ölçüm değildir. Yerel CPU süresi O1 süresi diye yazılmaz.

## Test seti

`test-seti/` altında sıralı oturum: `frames/`, `expected.json`, `manifest.json`. `degerlendir.sh` çevrimdışı `sonuc.json` üretir. Alanlar `metrik_adi`, `metrik_degeri` ve `ek_metrikler`.

Temsilî Observation kayıtları geliştirme testinde kullanılır. Bağımsız başarı skoruna karıştırılmaz.
