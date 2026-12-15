# training/

Eğitim ve dönüştürme betikleri. Eğitim Google Colab'da (GPU), TIDL derlemesi x86 Ubuntu 22.04'te (WSL2) yapılır; kartta yalnızca çıkarım çalışır.

| Sıra | Betik | Nerede | Görev |
|---|---|---|---|
| 1 | `mvtec_hazirla.py` | Colab | **Kullanılan veri:** MVTec AD carpet'i indirir → `veri/egitim` (250), `veri/dogrulama` (30), `test-seti/` (117), `veri/demo`, `veri/bolme.csv` |
| 1b | `veri_bol.py` | PC / Colab | (Kendi çekimler için) ham çekimler + `meta.csv` → `veri/egitim`, `veri/dogrulama`, `test-seti/` (parça bazlı, sızıntı denetimli) |
| 2 | `egitim_colab.ipynb` → `egitim.py` | Colab | EfficientAD-S öğrenci eğitimi, kantiller ve eşik |
| 3 | `onnx_disa_aktar.py` | Colab / PC | Normalizasyonları gömülü tek ONNX grafiği, PyTorch ile sayısal doğrulama |
| 3b | `esik_belirle.py` | Colab | Karar eşiğini 280 sağlam eğitim+doğrulama görüntüsünün skorlarından belirler (test setine bakmaz) |
| 4 | `derle_tidl.py` | WSL2 (edgeai-tidl-tools 11_00_08_00) | INT8 / karma 16-bit TIDL derlemesi, hızlandırıcı raporu, PC'de emülasyonla AUROC |
| – | `tidl_kurulum.sh` | WSL2 | edgeai-tidl-tools kurulumu (bir kez) |
| – | `pdn.py`, `sentetik.py` | – | Ağ tanımı; sentetik kusur (izleme ve kalibrasyon için) |
| – | `duman_verisi.py` | – | Yalnızca boru hattı testi için sentetik doku (teslimde kullanılmaz) |

`meta.csv` örneği: `meta_ornek.csv`.
