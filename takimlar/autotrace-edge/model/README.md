# model/

`training/paketle.sh` ile açılan derlenmiş model paketi `model/paket/` altına gelir: `*.onnx`, `artifacts/` (TIDL, AM67A, SDK 11.0), `param.yaml`. `src/tespit.py` ilk bulduğu `.onnx` dosyasını ve `artifacts/` klasörünü kullanır. Paket 50 MB'ı aşarsa HuggingFace'e yüklenip `indir.txt` kullanılmalıdır.
