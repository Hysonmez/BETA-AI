# model/

YOLOX-s-lite (takımımızın sıfırdan eğittiği model), TI AM67A hızlandırıcısı (C7x/MMA) için derlenmiş hali.
Tüm dosyalar repoda; `indir.txt` kullanılmıyor.

| Dosya | Açıklama |
|---|---|
| `model.onnx` | ONNX modeli (IR 9, opset 17). Giriş `input` 1x3x640x640 float32 (BGR, 0-255), çıkış `dets` (x1,y1,x2,y2,skor) ve `labels`. |
| `model.prototxt` | TIDL algılama başı tanımı (CODE_TYPE_YOLO_X, 3 sınıf, skor eşiği 0.05, NMS 0.65). |
| `artifacts/` | edgeai-tidl-tools 11_00_06_00 ile SOC=am67a için derlenmiş TIDL ağı (`subgraph_0_tidl_net.bin`, `subgraph_0_tidl_io_1.bin`) ve ONNX Runtime üst verisi. Tüm ağ tek alt grafikte, hızlandırıcıda çalışır. |
| `derleme_bilgi.txt` | Derleme ayarlarının özeti. |

Model çıkış numaraları: `0 araba`, `1 arama_kurtarma`, `2 insan`. Proje `araba` sınıfını kullanmaz; bu çıktı `src/` kodunda atılır.
