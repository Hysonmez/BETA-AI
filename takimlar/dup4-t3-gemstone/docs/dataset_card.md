# Veri seti kartı

V1.3 redüktör alt montajı. Kart, toplanacak fiziksel setin sözleşmesidir. Setin kendisi henüz çekilmemiştir. Skor üretmez.

## Sınıflar

| Kimlik | Sınıf | Etiket |
| --- | --- | --- |
| 0 | shaft | mil |
| 1 | bearing | rulman |
| 2 | washer | pul |
| 3 | circlip | segman |
| 4 | cover | kapak |

Montaj durumları (`FULL`, `PARTIAL`, `MISSING`, `UNKNOWN`) ayrı sınıf değildir. Hata kodları E01–E04 da YOLO sınıfı değildir.

## Gruplar

Eğitim görüntüleri oturuma göre ayrılır: yüzde 70 train, yüzde 10 validation, yüzde 20 test. Bir oturumun kareleri gruplar arasında bölünmez. Ayrım `training/dataset/split_dataset.py` içindedir.

Bağımsız sıralı test bu yüzde hesabının içinde değildir. Düzen:

- `test-seti/manifest.json`
- `test-seti/session_001/frames/`
- `test-seti/session_001/expected.json`
- `test-seti/session_002/frames/`
- `test-seti/session_002/expected.json`

Bu klasörler fiziksel çekimden sonra doldurulur. Şu anda manifest ve oturum kareleri yoktur. `test-seti/goruntuler/` eski kare/daire denemesidir; montaj test seti sayılmaz.

## Puanlama sınırı

`expected.json` rolü `evaluation_only` olur. İçinde karar noktası, kare kimliği, artan `timestamp_ms` ve E01–E04 kümesi bulunur. Observation, Decision, Recovery ve Verify bu dosyayı okumaz. Micro F1 tanımı `docs/EVALUATION_PROTOCOL.md` içindedir ve burada değiştirilmez.

A, B, C ve D aynı bağımsız oturumları kullanır. Temsilî örnek JSON dosyaları yarışma test seti değildir.
