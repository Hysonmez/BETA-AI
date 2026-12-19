# Eğitim

Bu klasör, teslim edilen modelin (`s640_ft`) nasıl eğitildiğini ve derlendiğini kayıt altına alır.

## Ortam

- TI edgeai-tensorlab / edgeai-modelmaker (kart için eğitim ve TIDL derleme aracı)
- Eğitim: NVIDIA RTX 5070 dizüstü GPU, Ubuntu
- Hedef cihaz: AM67A (T3-GEM-O1), INT8 TIDL derlemesi

## Klasördeki dosyalar

| Dosya | Ne işe yarar |
|---|---|
| `config_s.yaml` | 1. aşama: `yolox_s_lite`, VisDrone araç kümesi, 30 epoch (s640) |
| `config_s_640.yaml` | 1. aşamanın derlemesi (eğitim kapalı, yalnız AM67A derlemesi) |
| `config_ft.yaml` | 2. aşama: kendi karelerimizle ince ayar, 15 epoch (s640_ft) |
| `liste.csv` | İnce ayarda kullanılan 150 karenin listesi (video, kare no, saniye) |
| `s640_run.log`, `s640_ft_run.log` | Eğitim kayıtları (giriş boyutu ve ayarlar görünür) |

## Veri

- **VisDrone2019-DET:** car, van, truck, bus sınıfları tek `arac` sınıfında birleştirildi, COCO biçimine çevrildi (7.019 görüntü).
- **Kendi karelerimiz (ince ayar):** 150 kare, beş videodan, test aralıklarından en az 10 sn uzak (ayrıntı: [../README.md](../README.md), "Veri ayrımı"). CVAT'ta etiketlendi (YOLO dışa aktarımı), COCO'ya çevrilip VisDrone ile birleştirildi (kendi kareler 5 kez tekrarlandı: toplam 7.769 görüntü).
- Test seti (`../test-seti/`) eğitimde ve ince ayarda kullanılmadı.

## Aşama 1: s640

```bash
cd edgeai-tensorlab/edgeai-modelmaker
./run_modelmaker.sh AM67A config_s.yaml        # eğitim + derleme
./run_modelmaker.sh AM67A config_s_640.yaml    # 640 girişli AM67A derlemesi (eğitim kapalı)
```

- Model: `yolox_s_lite`, başlangıç ağırlığı TI model zoo `yolox_s_lite_640x640` (COCO)
- 30 epoch, batch 8, `high_accuracy_preset` (algılama eşiği 0,05, en çok 500 kutu, 12 kareli kalibrasyon, INT8)
- Eğitim kaydında (`s640_run.log`) giriş boyutu 640×640 görünür; teslim paketinin `param.yaml`'ı da 640 giriş bekler.

## Aşama 2: ince ayar (s640_ft)

```bash
./run_modelmaker.sh AM67A config_ft.yaml
```

- Başlangıç: aşama 1'in 30. epoch ağırlıkları (`epoch_30_weights.pth`)
- 15 epoch, batch 8, öğrenme oranı 0,0001, aynı `high_accuracy_preset`
- ModelMaker doğrulama kümesinde mAP@0,5: 0,771 → 0,788 (INT8 derlemede 74,2 → 74,6). Kendi test setimizde ise iyileşme görülmedi (bkz. [../README.md](../README.md), "Sonuçlar").

## Çıktıyı repoya alma

Derleme paketi `data/projects/<proje>/run/<ad>/yolox_s_lite/compilation/pkg/*_onnxrt_AM67A.tar.gz` içinde oluşur. Teslim edilen paket `../model/` altına konur; `../kurulum.sh` paketi açar.

## Diğer denemeler

Daha küçük modeller ve derleme ayarları için `config_vehicle.yaml` (nano), `config_nano_ha.yaml`, `config_tiny_ha.yaml` dosyaları da burada saklanır. Sonuçları ana README'deki tabloda yer alır.

Not: Yapılandırma dosyalarındaki yollar (`/home/...`) eğitim bilgisayarına aittir.
