# Model artefaktları

`baseline.npz` Gemstone CPU üzerinde çalışan üç ağırlık ve bias içerir. `baseline.onnx` aynı ağırlıkları 1×1 Conv olarak uygular. Girdi [1, 3, 8, 8], çıktı [1, 1, 8, 8] FP32 logits. En yüksek skorun seçimi ve sigmoid işlem hattında CPU tarafından hesaplanır. TIDL için derlenmiş ikili bu geliştirme sürümüne dahil değildir.
