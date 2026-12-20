# training/

Şamandıra tespit modelinin sentetik veri üretiminden eğitime kadar olan betikleri. Eğitim verisi bu klasörde yoktur.

| Betik | Görev | Ortam |
|---|---|---|
| `1_arkaplan_sil.py` | Şamandıra fotoğraflarının arka planını `rembg` (u2netp) ile siler, kırpılmış saydam PNG'ler üretir. | PC (`pip install rembg pillow onnxruntime`) |
| `2_veri_uret.py` | Kırpılmış şamandıraları deniz arka planlarına perspektife uygun ölçekte yapıştırır; YOLO biçiminde 3.000 görsel + etiket ve `data.yaml` üretir (%85 train / %15 val). | PC (`pip install pillow`) |
| `3_egitim_yolov8s.py` | YOLOv8s ile eğitim ve ONNX dışa aktarım (640×640, opset=12). | Google Colab (GPU) |

## Çalıştırma

```bash
# 1) Arka plan temizleme (klasör yolları betiğin başındaki ayarlardan değiştirilebilir)
python 1_arkaplan_sil.py

# 2) Sentetik veri üretimi
python 2_veri_uret.py

# 3) Colab'da eğitim + ONNX dışa aktarım
pip install ultralytics
python 3_egitim_yolov8s.py --data /content/yolo_sentetik_veriseti/data.yaml
```

Üretilen `best.onnx`, `model/best.onnx` olarak repoya konur.

Not: `1_arkaplan_sil.py` ilk çalışmada u2netp modelini indirir; bu yalnızca eğitim öncesi veri hazırlama içindir, değerlendirme (`degerlendir.sh`) internetsiz çalışır.
