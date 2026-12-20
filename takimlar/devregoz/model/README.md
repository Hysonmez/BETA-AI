# model/

| Dosya | Üreten | Not |
|---|---|---|
| `manifest.json` | elle + `training/export_onnx.py` çıktıları | Kod ile model arasındaki tek sözleşme (`src/devregoz/manifest.py`) |
| `model.onnx`, `model.prototxt` | `training/export_onnx.py` | Giriş 1×3×640×640 float32 BGR, çıkış `dets`, `labels` |
| `artifacts/` | `training/compile_tidl.py` | TIDL 11_00_06_00, c7x_firmware_version 11_00_00_00 |
| `SHA256SUMS` | `scripts/model_sums.sh` | `kurulum.sh` ve değerlendirme bunu doğrular |
| `beklenen.json` | elle kontrol edilmiş etiketlerden sayım | Kart tanıma ve eksik/fazla karşılaştırması; değerlendirmede kullanılmaz |

Dosyalar repoda taşınır (her biri 50 MiB altında). Bu sınır aşılırsa yalnızca HuggingFace/Kaggle + `indir.txt` + SHA256 yolu kullanılır.
