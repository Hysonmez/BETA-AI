# training/

Modeli eğitmek ve hızlandırıcı için derlemek için kullanılan ayar dosyaları ve betikler. Eğitim kartta değil, bilgisayarda ya da Google Colab'da (NVIDIA GPU) yapıldı; derleme Colab'da (CPU) yapıldı. Veri bu klasörde yok; nitelikleri ana README'nin "Model" başlığında.

| Dosya | Ne yapar |
|---|---|
| `tamga_yolox_nano_lite_640.py` | 1. aşama: TI COCO `yolox_nano_lite` ağırlığından Seraphim'de 640 girişle ince ayar; yalnız 1. tur koşuldu (`tamga_640_epoch1.pth`) |
| `tamga_yolox_nano_lite_640b.py` | 2. aşamanın temel ayarı (`tamga_v2_nano.py` bunu `_base_` olarak kullanır) |
| `ATIF.csv` | Eğitimdeki 14.351 Open Images görüntüsünün yazar, başlık ve lisans (CC BY 2.0) listesi |
| `tamga_v2_nano.py` | 2. aşama: Seraphim + dronsuz + sentetik veriyle 9 tur (`v2n_epoch9`) |
| `v5/tamga_v5.py` | 3. aşama: `v2n_epoch9`'dan 3 tur ince ayar; Seraphim tamamı + dronsuz + sentetik + AOT + Halmstad **eğitim** yarısı. Seçilen: 3. tur, EMA ağırlığı |
| `v5/json_v5.py` | 3. aşama eğitim listesini (111.400 görüntü) kurar |
| `v6/tamga_v6.py` | 4. aşama (**teslim edilen model**): v5'in 3. turundan 2 tur; v5 listesi + Open Images yakın plan kuş (3.500) / uçak (1.000). Seçilen: 2. tur, EMA ağırlığı |
| `v5/egit.py`, `v5/aktar_hepsi.py`, `v6/…` | Colab eğitim yürütücüsü (kopmada sürdürür) ve her turu ONNX'e aktarma |
| `halmstad_bolme/` | Halmstad'ın video bloğu bölmesi (eğitim / doğrulama / test), etiket okuyucusu ve test seti özetleri |
| `onnx_aktar.py` | Ağırlığı TI lite dönüşümüyle ONNX'e aktarır (opset 17; çıkış `dets` + `labels`) |
| `tidl_derle.py` | ONNX → TIDL derlemesi (AM67A, 8 bit + baş çıkışları 16 bit, kalibrasyon) |
| `secim/` | 8 bit aday ölçümü (`tidl_tek.sh`), seçim kuralları (`sec.py`, v6 değiştirme kuralı `sec_v6.py`), `ortak2` doğrulama setinin kurulumu, kalibrasyonun 24 karesi |

## Ortam
- Eğitim: Python 3.10, PyTorch 2.4.0 (CUDA 12.1), mmcv 2.2.0, mmdet 3.3 — T3 çatalı [edgeai-tensorlab](https://github.com/t3gemstone/edgeai-tensorlab) (`edgeai-mmdetection`, `edgeai-mmdeploy`, `edgeai-modeloptimization`).
- Derleme: Python 3.10, `onnxruntime_tidl` 1.15.0 ve AM67A `tidl_tools` (TI, sürüm 11_00_00_00), `c7x_firmware_version` 11_00_00_00.

## Adımlar
```bash
# eğitim (edgeai-mmdetection klasöründe)
python tools/train.py ../../training/tamga_v2_nano.py --amp      # 2. aşama
python tools/train.py ../../training/v5/tamga_v5.py               # 3. aşama (@KOK@ yerine kök dizin)
# ONNX
python ../../training/onnx_aktar.py ../../training/tamga_v2_nano.py <agirlik.pth> <cikti_klasoru>
# TIDL derleme (TIDL_TOOLS_PATH ve LD_LIBRARY_PATH tidl_tools'u göstermeli)
ON16=167,181,194 python tidl_derle.py model.onnx model.prototxt <kalibrasyon_seti> artifacts ../src 24   # kareler: secim/kalibrasyon_kareleri.txt
```
`model.prototxt`'teki `confidence_threshold` 0,01'dir. Daha yüksek bir eşik, mAP'yi düşük skorlu tespitleri keserek düşürür; uygulama eşiği `model_bilgisi.json`'daki `skor_esigi` ile ayrıca verilir.
