# Atıf ve üçüncü taraf kaynaklar

Bu dosya, projede kullanılan veri, model ve yazılımların kaynaklarını ve lisans durumlarını kayıt altına alır.

## Veri

### VisDrone2019-DET (eğitim verisi)

- **Hazırlayan:** AISKYEYE ekibi, Machine Learning and Data Mining Lab, Tianjin University, Çin
- **Kaynak:** https://github.com/VisDrone/VisDrone-Dataset
- **Atıf:** Pengfei Zhu, Longyin Wen, Dawei Du, Xiao Bian, Heng Fan, Qinghua Hu, Haibin Ling. "Detection and Tracking Meet Drones Challenge." IEEE Transactions on Pattern Analysis and Machine Intelligence, cilt 44, sayı 11, s. 7380–7399, 2021.
- **Lisans durumu:** Resmi depoda açık bir lisans metni yoktur. Hugging Face gibi üçüncü taraf aynalarında CC BY-NC-SA 3.0 olarak geçer (resmi bir bildirim değildir). Bu nedenle veriyi yalnızca ticari olmayan yarışma ve araştırma amacıyla kullandık.
- **Kullanım:** model eğitimi (7.019 görüntü, car/van/truck/bus sınıfları tek `arac` sınıfında birleştirildi). Görüntüler bu repoda yer almaz.

### Takımın kendi videoları (test seti ve ince ayar kareleri)

- **Çeken:** Hizar takımı, üst geçitten, kendi kamerasıyla.
- **Kullanım:** 500 karelik test seti (`test-seti/`, plakalar ve yüzler bulanıklaştırılmıştır) ve 150 karelik ince ayar kümesi (kareler repoda yer almaz, yalnızca `training/liste.csv`).
- Üçüncü taraf video ya da görüntü kullanılmamıştır.

## Model ve yazılım

| Kaynak | Ne için | Lisans |
|---|---|---|
| YOLOX (Megvii) | model mimarisi ve başlangıç ağırlıkları (`yolox_s_lite`, TI model zoo üzerinden) | Apache-2.0 |
| TI edgeai-tensorlab / edgeai-modelmaker (Texas Instruments) | eğitim ve TIDL derleme aracı | ilgili depodaki lisans |
| ByteTrack (Zhang ve ark., ECCV 2022) | takip yönteminin fikri; kod sıfırdan yazıldı | yalnızca fikir |
| onnxruntime | model çalıştırma | MIT |
| NumPy | sayısal işlemler | BSD-3 |
| OpenCV | görüntü işleme | Apache-2.0 |

## Lisanslar

- **Kod:** MIT ([LICENSE](LICENSE)).
- **Model ağırlıkları:** VisDrone'un ticari olmayan koşullarıyla yayımlanan verisiyle eğitildikleri için ticari olmayan lisansla paylaşılır ([model/MODEL_LICENSE.md](model/MODEL_LICENSE.md)).
