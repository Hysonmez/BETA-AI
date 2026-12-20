# LIVE 02 modelleri

Derinlik için fd.onnx ile fd/ ve segmentasyon için seg/fd.onnx ile seg/fd/ birlikte gereklidir. meta.json ağ genişliğini, correction.json ile weights.npz ise karttaki maske düzeltmesini tanımlar. Kurulum SHA256SUMS listesini denetler. Eğitim arşivine erişim gerekmez.

FastDepth başlangıç modeli [Axelera](https://github.com/axelera-ai-hub/voyager-sdk/blob/latest/ax_models/zoo/torch/fastdepth-nyudepthv2-onnx.yaml) üzerinden edinilmiştir. [MIT bildirimi](LICENSE-FastDepth) korunmuştur.

YOLO11n-seg © Ultralytics, [AGPL-3.0](../LICENSE-AGPL-3.0). [Özgün ağırlıklar](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt) ve [kaynak](https://github.com/ultralytics/ultralytics/tree/v8.3.160). MSG-NöroPL, 20 Aralık 2026 tarihinde yayıma hazırladığı sürümde ham tespit ve prototip çıkışlarını dışarı aktardı, grafiği sabitledi, havuzlama ve ters evrişim işlemlerini dönüştürdü, TIDL INT16 derlemesi ile maske düzeltmesi ekledi. Bu sürüm garanti olmadan sunulur.

## Model dönüştürme

Kartta yeniden derleme gerekmez. Geliştirme bilgisayarında Python 3, ultralytics 8.3.160, torch 2.5.1, ONNX 1.16.2, NumPy ve ONNX Runtime ile boş bir klasörde build/export.py betiğine özgün .pt dosyasını ve float32 biçiminde 16×1×3×H×W RGB girdisi içeren bir .npy dosyasını sırayla verin. Değerler 0–1 aralığındadır. W için meta.json içindeki width, H için 3W/4 kullanılır. Aynı klasörden TI Edge AI TIDL 11 derleme ortamında TIDL_TOOLS_PATH ayarlıyken build/tidl.py betiğini compile argümanıyla çalıştırın. İlk sekiz girdi kalibrasyonda kullanılır. Farklı görüntüler farklı sayısal sonuçlar üretebilir. src/correction.py içindeki coefficients ve fit fonksiyonları TIDL ve FP32 çıktı çiftlerinden patch düzeltmesini oluşturur. Kurulumda hazır dosyalar kullanılır.
