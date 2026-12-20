# src/

Kart üzerinde çalışan çıkarım kodu. Kurulum bittikten sonra internet bağlantısı gerekmez.

- `vision/runtime.py` — V19 ONNX oturumu, 320×320 ön işleme ve kutu tespiti.
- `uygulama.py` — tek görüntüde tespit listesi yazar.
- `degerlendir.py` — `test-seti/` üzerinde kutu F1, FPS ve gecikme hesaplayıp `sonuc.json` yazar.
- `evaluation/` — karar noktası Micro F1 hazırlığı. Bağımsız sıralı oturum yokken resmî `sonuc.json` yazmaz.
