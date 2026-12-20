# src/

Kart üzerinde çalışan kod. Çıkarımın tamamı T3 Gemstone O1 üzerindedir ve internet gerekmez.

| Dosya | Ne yapar |
|---|---|
| `live.py` | Canlı uygulama: kamera, öğretme, denetleme, monitör arayüzü, klavye (`demo.sh` bunu başlatır) |
| `evaluate.py` | `test-seti/` üzerinde AUROC, hız ve CPU karşılaştırması; `sonuc.json` yazar (`degerlendir.sh` bunu çalıştırır) |
| `benchmark.py` | Ağ ve hafıza araması için hız ölçümü |
| `capture.py` | Kameradan görüntü kaydı (tarayıcıdan önizlemeli) |
| `monitor_test.py` | Monitörün kenarlardan kestiği payı gösteren desen |
| `gosterogret/` | Ortak kod: `features` (ONNX Runtime + TIDL), `memory` (hafıza ve en yakın komşu), `scoring`, `inspector` (öğret / bitir / denetle), `metrics` (AUROC), `camera`, `monitor` (DRM/KMS), `screen` (arayüz), `keyboard`, `overlay`, `stream` (web arayüzü), `config` |
