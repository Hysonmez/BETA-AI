# model/

| Dosya | İçerik |
|---|---|
| `model.onnx` | YOLOX-tiny-lite QR modeli, 1 sınıf, giriş 1×3×416×416 (BGR, 0–255), ONNX opset 11; kutu çözümü ve NMS modelin içinde. Çıkışlar: `dets` [1,N,5] (x1, y1, x2, y2, skor; 416'lık giriş koordinatında), `labels` [1,N] |
| `model.prototxt` | TIDL'in YOLOX başı tanımı (`CODE_TYPE_YOLO_X`, stride 8/16/32, güven eşiği 0,3, NMS IoU 0,45, en fazla 200 kutu) |
| `artifacts/` | TIDL ile INT8 derlenmiş dosyalar (Edge AI SDK 11.0, AM67A). onnxruntime'a `artifacts_folder` olarak verilir; 269 düğümün tamamı tek alt grafik olarak C7x/MMA'da çalışır |

Dosyalar repoda olduğu için `indir.txt` kullanılmaz. `artifacts/` SDK 11.0'a bağlıdır; başka bir SDK sürümünde
`training/tidl_derle.py` ile yeniden derlenmelidir.

SHA256:

```
5520584832bb5a6ed180225b7a5edfa28ddf41a941d79bf4bfdab76ec3e29cb7  model.onnx
cdf39806d5e92f6e03aebe60f0c028d28c85df3ffaadf643bc30badb79a6f9ca  model.prototxt
2b40b1a409a0feb20b51cb8db8ef141c21a76bd62decfe961bf64e9ec6b229b0  artifacts/subgraph_0_tidl_net.bin
f342b26224bad2576fd3315dde43e388a3fa1b60f7ae355c6a1e85dab7285d70  artifacts/subgraph_0_tidl_io_1.bin
```
