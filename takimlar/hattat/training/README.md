# training/

Eğitim ve derleme kartta değil, x86 bir bilgisayarda yapılır (WSL Ubuntu 22.04, yalnız CPU).
Eğitim verisi bu repoda yok; niteliği ana README'nin "Model" başlığındadır.

## Ortam

- Eğitim: TI `edgeai-tensorlab` r11.0 (`edgeai-mmdetection`, `edgeai-mmdeploy`), torch 2.4.0 (CPU),
  mmcv 2.2.0. Başlangıç ağırlığı: TI'nin COCO üzerinde eğittiği
  `yolox_tiny_lite_416x416_20220217_checkpoint.pth`.
- Derleme: TI `edgeai-tidl-tools` 11_00_06_00, `SOC=am67a`,
  `c7x_firmware_version=11_00_00_00` (kartın Edge AI 11.0 aygıt yazılımıyla aynı başlık).

## Dosyalar ve sıra

| Adım | Dosya | Ne yapar |
| --- | --- | --- |
| 1 | `veri_hazirla.py <ham> <cikis>` | Roboflow dışa aktarımlarından COCO setleri ve `test-seti/` üretir. Bölme video bazlıdır. İzolatör için kartla aynı 2×2 karolama (1920×1080 → 1024×576 → 640×360). |
| 2 | `egit.sh direk izolator` | İki modeli eğitir. Yapılandırmalar: `yolox_tiny_lite_direk.py`, `yolox_tiny_lite_izolator.py` (`yolox_tiny_lite_direk1280.py` 1280 girişli deneme). |
| 2b | `egit.sh direk_ince izolator_ince` | 2. adımın en iyi ağırlığından baştan sona mozaiksiz ince ayar (`yolox_tiny_lite_*_ince.py`). Repodaki modeller bu adımdan gelir. |
| 3 | `disa_aktar_derle.sh direk_ince izolator_ince` | En iyi ağırlığı (doğrulama mAP@0.5) sabit girişli ONNX + prototxt olarak dışa aktarır, `derle.py` ile TIDL'e derler ve `model/<ad>/` altına yazar. |
| 4 | `karsilastir.py model/<ad> <goruntuler> [--karo]` | Aynı görüntülerde CPU (ONNX Runtime) ile TIDL (x86 benzetimi) çıktısını karşılaştırır: kutu sayısı, IoU, skor farkı. |
| İkinci aşama | `ttpla_akis.py`, `tel_egit.py`, `derle_tel.py` | Tel segmentasyonu denemesi (henüz uygulamada kullanılmıyor, bkz. ana README "Hat takibi"). `ttpla_akis.py` TTPLA zip'ini (4,2 GB) HTTP Range ile diske indirmeden okuyup tel maskeleri üretir. `tel_egit.py` MobileNetV2-UNet'i eğitir ve boyutları yazılmış ONNX'e aktarır (TIDL bunu ister). `derle_tel.py` TIDL derlemesini yapar. |

`derle.py`'nin modelde yaptığı tek değişiklik: TI dışa aktarımındaki `labels` çıkışı int64'tür;
TIDL çıkışında bu, skorların tam sayıya kesilmesine (hepsi 0) yol açıyordu. Çıkışa `Cast(FLOAT)`
eklenir; kod da kutu çıkışını adıyla değil şekliyle (son boyut 5) seçer.

Prototxt'te de bir değişiklik vardır: dışa aktarımın `confidence_threshold: 0.3` değeri
`--esik` ile 0.05 yapılır (CPU yolundaki eşikle aynı). 0.3'te TIDL düşük skorlu kutuları attığı için
test setinde mAP@0.5 0,467'de kalıyordu; 0.05 ile 0,516 (kartta ölçülen değerle aynı).
