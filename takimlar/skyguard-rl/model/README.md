# model/

| Dosya | İçerik |
|---|---|
| `skyguard_yolov8n_kesik.onnx` | Drone/kuş için eğitilmiş, etkinleştirmeleri ReLU olan YOLOv8n (giriş 416), tespit başlığından önce kesilmiş (6 çıktı) |
| `artifacts/` | AM67A (J722S) TIDL hızlandırıcısı için derlenmiş dosyalar (Edge AI SDK 11.0, 8 bit) |
| `siniflar.txt` | Sınıf sırası: `0 drone`, `1 bird` |
| `model_bilgi.json` | Giriş boyutu, kesim noktaları, derleme ayarları |

Bu dosyalar `training/SkyGuard_Egitim.ipynb` ile üretilir. Toplam boyut ~15 MB olduğundan repoda
tutulur; HuggingFace/Kaggle bağlantısı (`indir.txt`) gerekmez.
