# training/

Güvenli iniş segmentasyon modelinin eğitim ve dönüştürme betikleri. Eğitim kartta değil, bir
bilgisayarda (NVIDIA ekran kartı ile) yapılır. Eğitim verisi bu klasöre konmaz; `veri/` klasörü
`.gitignore` ile dışarıda tutulur.

| Betik | İşi |
|---|---|
| `1_indir.py` | UAVid veri setini HuggingFace'ten `veri/ham/` klasörüne indirir (~6,5 GB) |
| `2_hazirla.py` | Renkli UAVid maskelerini sınıf numarasına çevirir, 1280x720'ye küçültür; uçuş bazında eğitim / doğrulama / test ayrımı yapar |
| `3_egit.py` | Modeli eğitir; en iyi doğrulama mIoU'lu ağırlık `cikti/en_iyi.pt` |
| `4_aktar.py` | ONNX'e aktarır (opset 17) ve test uçuşlarında ölçer |
| `derle_kur.sh`, `5_derle.py` | TIDL derleme ortamı (edgeai-tidl-tools 11_00_06_00, x86 Ubuntu 22.04) ve modelin AM67A için derlenmesi; derleme tamamlandı, sonucu x86'da taklit ortamında ölçüldü; kartta denenmedi |
| `renk_kontrol.py` | Görüntü ve maskeyi üst üste çizerek etiket renklerini kontrol eder |
| `model.py`, `ortak.py` | Model tanımı; sınıflar, ön işleme ve metrik hesabı |

Ortam: Python 3.12, PyTorch 2.14.1 (CUDA 12.6), RTX 4060 Laptop GPU.

```bash
python 1_indir.py
python 2_hazirla.py
python 3_egit.py
python 4_aktar.py
```
