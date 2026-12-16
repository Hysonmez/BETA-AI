# training/

Eğitim ve dönüştürme betikleri. Eğitim Google Colab'da (GPU), TIDL derlemesi x86 Ubuntu 22.04'te (WSL2) yapılır; kartta yalnızca çıkarım çalışır.

| Sıra | Betik | Nerede | Görev |
|---|---|---|---|
| 1 | `mvtec_hazirla.py` | Colab | **Kullanılan veri:** MVTec AD carpet'i indirir → `veri/egitim` (250), `veri/dogrulama` (30), `test-seti/` (117), `veri/demo`, `veri/bolme.csv` |
| 1b | `veri_bol.py` | PC / Colab | (Kendi çekimler için) ham çekimler + `meta.csv` → `veri/egitim`, `veri/dogrulama`, `test-seti/` (parça bazlı, sızıntı denetimli) |
| 2 | `egitim_colab.ipynb` → `egitim.py` | Colab | EfficientAD-S öğrenci eğitimi, kantiller ve eşik |
| 3 | `onnx_disa_aktar.py` | Colab / PC | Normalizasyonları gömülü tek ONNX grafiği, PyTorch ile sayısal doğrulama |
| 3b | `esik_belirle.py` | Colab | Karar eşiğini 280 sağlam eğitim+doğrulama görüntüsünün skorlarından belirler (test setine bakmaz) |
| 4 | `tidl_uyumlu.py` | PC | ONNX'i TIDL 11.0'a uygun, birebir eşdeğer biçime çevirir (4×4→5×5 dolgusuz, girdi 260, fark katmanı ayrık) → `model/gemdenetim_s_tidl.onnx` |
| 5 | `derle_tidl.py` | WSL2 (edgeai-tidl-tools 11_00_08_00) | 16-bit / INT8 TIDL derlemesi (kanal başına nicemleme), hızlandırıcı raporu, PC'de TIDL emülasyonuyla CPU karşılaştırması |
| – | `tidl_kurulum.sh` | WSL2 | Yalın edgeai-tidl-tools kurulumu: onnxruntime_tidl + AM67A tidl_tools (bir kez) |
| – | `pdn.py`, `sentetik.py` | – | Ağ tanımı; sentetik kusur (izleme ve kalibrasyon için) |
| – | `duman_verisi.py` | – | Yalnızca boru hattı testi için sentetik doku (teslimde kullanılmaz) |

`meta.csv` örneği: `meta_ornek.csv`.

TIDL derlemesi (WSL2'de, takım klasöründen):

```bash
bash training/tidl_kurulum.sh && source ~/tidl-ortam.sh
python3 training/tidl_uyumlu.py --dogrula
python3 training/derle_tidl.py --ad b16 --bit 16 --kalibrasyon veri/egitim --dogrula test-seti --dogrula-sayi 10
python3 training/derle_tidl.py --ad int8 --kalibrasyon veri/egitim --dogrula test-seti --dogrula-sayi 10
```

Notlar: TIDL araçları boşluk/ASCII dışı karakter içeren yolları açamaz (betik ASCII bir çalışma klasörü
kullanır). PC emülasyonu yavaştır (i7-11800H'de kare başına ~75 sn), derleme ~25 dk sürer. TIDL içe aktarıcısı
derlemeyi bitirdikten sonra kapanışta çökebildiği için derleme ayrı bir süreçte yapılır ve çıktılar denetlenir.
