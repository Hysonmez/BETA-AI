# model/

| Dosya | Model | Giriş → çıkış |
|---|---|---|
| `optik_rf_v2.onnx` | Optik kanal sağlığı, RandomForest (50 ağaç) | `input` float32 [N, 8] → `label` int64 [N], `probabilities` float32 [N, 3] |
| `optik_model_bilgisi.json` | Hiperparametreler, özellik sırası, test oturumları ve test metrikleri | |
| `rf_baglanti.onnx` | RF bağlantı sağlığı, RandomForest (300 ağaç) | `features` float32 [N, 9] → `label`, `probabilities` |
| `rf_ozellik_tanimi.json` | RF modelinin 9 özniteliğinin tanımı ve sırası | |
| `iha_yolov8n.onnx` | YOLOv8n İHA tespiti (tek sınıf) | `images` float32 [1, 3, 640, 640] → [1, 5, 8400] (cx, cy, w, h, skor) |

Tüm dosyalar repodadır; indirme gerekmez. Hepsi onnxruntime `CPUExecutionProvider` ile O1'in işlemcisinde çalışır.

## Çalıştırma ortamı

Bu sürümde üç ONNX dosyası da CPU üzerinde çalışır. YOLOv8n için derlenmiş TIDL çıktıları pakete dahil değildir. [Canlı karar kuralları](../src/README.md) optik modelin dışında uygulanır.
