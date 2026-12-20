# src/

Kart (T3 Gemstone O1, AM67A) üzerinde çalışan kod. İkisi de modeli ONNX Runtime'ın
`TIDLExecutionProvider`'ı ile, `model/artifacts/` içindeki derlenmiş TIDL ağıyla çalıştırır.
Çıkarımın tamamı kartta yapılır, internet gerekmez. TIDL root yetkisi ister.

| Dosya | Ne yapar |
|---|---|
| `degerlendir.py` | `test-seti/` üzerinde mAP@0.5, mAP@0.5:0.95, precision/recall, FPS ve gecikme ölçer; `sonuc.json` yazar. Model çıktısını `test-seti/siniflar.txt`'e sınıf adıyla eşler, listede olmayan `araba` tespitlerini atar. `degerlendir.sh` bunu çağırır. `--cpu` ile yalnız CPU'da çalışır (karşılaştırma için). |
| `kart_calistir.py` | Canlı uygulama: CSI IMX219 kamera (ya da USB kamera, video, resim klasörü) ile gerçek zamanlı tespit; kutuları çizer, FPS gösterir, isteğe bağlı olarak tarayıcıdan izleme (`--yayin 8080`) ve kayıt yapar. Varsayılan olarak yalnız `arama_kurtarma` ve `insan` gösterilir; modelin `araba` çıktısı atılır. |

Ön işleme eğitimle aynıdır: BGR, 0-255, uzun kenar 640 olacak şekilde oranlı küçültme, sağ/alt 114 dolgu.
