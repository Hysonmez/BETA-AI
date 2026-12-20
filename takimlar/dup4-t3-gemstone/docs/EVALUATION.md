# Bilimsel değerlendirme

Bu katman `docs/EVALUATION_PROTOCOL.md` protokolünü uygular. Protokolün kendisi değişmez. `degerlendir.sh` bu aşamada değişmez.

## Ana metrik

Her etiketli karar noktasında E01, E02, E03 ve E04 ayrı ayrı var ya da yok sayılır. A ve B yalnız kendi kodlarını üretebilir. Üretmedikleri kodlar tahminde yoktur ve yine aynı evrene girer.

- TP: kod hem beklenen kümede hem tahmindedir
- FP: tahmindedir, beklenen kümede yoktur
- FN: beklenen kümededir, tahmindedir yoktur
- Micro F1 = 2TP / (2TP + FP + FN)
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)

Payda sıfırsa değer tanımsızdır. Yerine 0 veya 1 yazılmaz. Kod bazlı F1 aynı formülle, kodun kendi sayaçlarından hesaplanır.

| Deney | producer | Üretebileceği kodlar |
| --- | --- | --- |
| A | `yolo` | E01 |
| B | `yolo_opencv` | E01, E02 |
| C | `decision_engine` | E01, E02, E03, E04 |
| D | `decision_engine` | E01, E02, E03, E04 |

C ve D aynı hata mantığını paylaşır. D'nin Verify ve Recovery farkı Micro F1 dışındadır. Karşılaştırma aynı oturumlarda ve aynı karar noktalarında yapılır. Eksik, fazla veya tekrarlı karar noktası ve eksik oturum puanlamayı durdurur.

`expected.json` rolü `evaluation_only` olmalıdır. Yalnız `src/evaluation/` okur. Tahmin, Recovery veya Verification kaydına taşınırsa değerlendirme durur.

## F1 dışı ölçüler

Plan bulunma oranı, `PLAN_FOUND` / bütün karar noktalarıdır. Geçerli plan oranı, geçişleri reçetede tutan plan / bütün karar noktalarıdır. Plan geçerlilik oranı, geçişleri tutan plan / yalnız `PLAN_FOUND` üretilen plandır. Üretilen plan yoksa bu oran tanımsızdır. `PLAN_FOUND` tek başına plan geçerliliği değildir.

Her nokta şu kovaların birindedir: `ARAMA_SINIRI`, `NO_VALID_PLAN`, `NOT_REQUIRED`, doğrulanmamış reçete, geçişi uymayan plan, fiziksel olarak geçerli plan, sonuç üretilemeyen kayıt. Sonuç üretilemeyen kayıt paydadan çıkarılmaz. `ARAMA_SINIRI`, `cozum_bulunamadi` sayısına girmez.

İşlem sayısı yalnız fiziksel olarak geçerli planların `operation_count` toplamıdır. İşlem tasarrufu, aynı başlangıç ve aynı hedef durumuna sahip ve geçişleri de tutan referans planın işlem sayısı eksi adayın işlem sayısıdır. Durumlar farklıysa tasarruf yazılmaz. Referans sayı Recovery mesajına yazılmaz.

Verify SUCCESS, FAILED, UNVERIFIED ve mesaj üretilemeyen kayıt ayrı sayılır. Başarı oranı SUCCESS / bu dördünün toplamıdır. Toplam sıfırsa oran tanımsızdır.

Bu sayılar hata tespiti F1 değerine eklenmez. C ve D aynı F1 değerini verebilir.

## sonuc.json

`olcum/README.md` zorunlu alanları `metrik_adi` ve `metrik_degeri`dir. `ek_metrikler` sayı eşlemesidir. `ornek_sayisi` isteğe bağlı örnek sayısıdır. Bu protokolde örnek, Micro F1'e giren etiketli karar noktasıdır. Dört hata kodunun çarpımı değildir. FPS, gecikme ve RAM ölçülmediği için gövdeye konmaz. Micro F1 paydası sıfırsa gövde üretilmez.

Dosya ancak `manifest.json` rolü `independent_evaluation` olup `physical_data_collected` true ise ve `model/` altında V1.3 ONNX varsa yazılabilir. `test-seti/goruntuler` kare ve daire denemesidir; bu koşulu sağlamaz. `model/agirliklar.json` çalışan montaj modeli değildir. Bu depoda resmî sonuç üretilmez. Temsilî sayılar test belleğinde kalır. Hazırlık çalıştırıcısı `src/evaluation/runner.py` ve `degerlendir_v13.sh` içindedir. `degerlendir.sh` değişmez. Ayrıntı `docs/EVALUATION_RUNNER.md` dosyasındadır.
