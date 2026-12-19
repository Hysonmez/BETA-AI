# training/

14 şehirlik çok-bölgeli Zero-Shot DINOv2 → ResNet-18 damıtma eğitimi, ONNX dışa aktarımı ve TI AM67A 16-bit TIDL derleme betikleri:

- `mimari.py`: TIDL-dostu saf `ResNet-18 -> Linear(512, 256)` öğrenci ağı (49/49 NPU düğümü).
- `veri_uret.py`: USGS ortofotolarından siyah köşesiz döndürülmüş, mat-baskı/gölge/bulanıklık artırımlı eğitim ve ayrık test verisi üretimi.
- `egit_damitma.py` & `colab_egitim.ipynb`: DINOv2 (`dinov2_vits14`) Cosine Distillation + Aynı-Harita Zor Negatif Simetrik InfoNCE eğitim boru hattı (Google Colab GPU).
- `onnx_aktar.py`: Statik `1×3×224×224` opset 13 ONNX aktarımı ve TIDL operatör denetimi.
- `tidl_derle.py`: `x86_64` `edgeai-tidl-tools 11_00_06_00` üzerinde `tensor_bits=16` TIDL derlemesi (`model/tidl_artifacts/`).
- `egitim_gecmisi.json`: 45 epoch eğitim kaybı ve hiç görülmemiş doğrulama şehirlerindeki Zero-Shot `Recall@1` kayıtları.
