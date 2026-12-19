# model/

Bu klasörde kartta çalışan iki model ve onların üretildiği kaynak modeller var. Bütün dosyalar repoda; dışarıdan indirilecek dosya yok (`indir.txt` de yok).

| Klasör | İçerik | Kartta nerede çalışır |
|---|---|---|
| `tespit/` | Plaka dedektörü: `model.onnx` (ReLU'lu YOLOv8n, giriş 512×288 uint8, 6 baş çıkışı) + `artifacts/` (TIDL, 8 bit) + `hazirlik.json` | 157 düğümün tamamı C7x'te; DFL çözme + NMS işlemcide |
| `okuma/` | Plaka okuyucu: `model.onnx` (CCT-XS, giriş 128×64 uint8, çıkış 10 konum × 37 sınıf logit) + `artifacts/` (TIDL, 16 bit) + `hazirlik.json` | 305 düğümün tamamı C7x'te; yalnız son Softmax + argmax işlemcide |
| `kaynak/tespit/` | Eğitimden çıkan kayan noktalı ONNX (`plaka_relu_yolov8n.onnx`, 640×640) | çalışmaz; `training/tidl/tidlPrep.py` girdisi |
| `kaynak/okuma/` | fast-plate-ocr `cct-xs-v2-global-model` özgün ONNX + yapılandırması | çalışmaz; `training/tidl/tidlOcrPrep.py` girdisi |

`tespit/model.onnx` ve `okuma/model.onnx`, `kaynak/` altındaki modellerden `training/tidl/` betikleriyle bayt bayt aynı olarak yeniden üretilebilir (SHA-256 özetleri eşleşir). `artifacts/` klasörlerini TI `edgeai-tidl-tools` 11_00_06_00 ile derledik; bu dosyalar Edge AI SDK 11.0'a (C7x firmware 11.0.x) bağlı.

`SHA256SUMS` bütün model dosyalarının özetlerini tutar ve `kurulum.sh` kurulum sırasında bunları doğrular. Modeller değişirse dosya `python3 src/ortam.py --yaz` ile yenilenir.

## Derleme ayarları

| | Tespit | Okuma |
|---|---|---|
| Bit genişliği | 8 | 16 |
| `accuracy_level` | 1 | 0 |
| Kalibrasyon | 30 kare, 15 yineleme | 50 kırpım, 1 yineleme |
| `quantization_scale_type` | 0 | 0 |
| C7x'e verilen düğüm | 157 / 157 | 305 / 305 |

## Köken ve lisans

| Dosya | Köken | Lisans |
|---|---|---|
| `tespit/`, `kaynak/tespit/` | Ağırlıkları biz eğittik. Mimari Ultralytics YOLOv8n, aktivasyonlar ReLU ile değiştirildi. Başlangıç ağırlığı ve sözde etiket öğretmeni: Semihocakli `turkish-plate-recognition-w-yolov8-onnx-to-engine-cpp` (Apache-2.0) | Ultralytics YOLOv8 ile eğitildiği için AGPL-3.0 |
| `okuma/`, `kaynak/okuma/` | ankandrew `fast-plate-ocr` 1.1.0, `cct-xs-v2-global-model`; ağırlıklarına dokunulmadı, yalnız grafik TIDL için yeniden düzenlendi | MIT |
