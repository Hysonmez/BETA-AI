# training/

Modelin eğitimi, 16-bit TIDL derlemesi ve test setinin hazırlanması için kullanılan betikler ve ayarlar. Eğitim ve derleme kartta değil, bilgisayarda yapıldı; kartta yalnızca çıkarım çalışır.

| Dosya | Ne yapar |
|---|---|
| `yolo2coco.py` | D-Fire'ın YOLO etiketlerini ModelMaker'ın istediği COCO JSON biçimine çevirir; görüntü dışına taşan kutuları kırpar, 1 pikselden küçükleri atar. |
| `split_coco.py` | D-Fire **train** bölümünü görüntü bazında %90 eğitim / %10 doğrulama olarak böler (seed 0). |
| `config_egitim.yaml` | ModelMaker eğitim ayarı: `yolox_tiny_lite`, 30 epoch, batch 8, hedef cihaz AM67A. |
| `config_derleme_16bit.yaml` | ModelMaker derleme ayarı: eğitim kapalı, `tensor_bits: 16`, `detection_threshold: 0.05`. |
| `hazirla_test_seti.py` | D-Fire **test** bölümünden `test-seti/`'ni üretir (500 görüntü, seed 0, kişisel veri listesi hariç). |
| `test_seti_haric.txt` | Kişisel veri içerebileceği için test setine alınmayan görüntüler ve gerekçesi. |
| `kontak_sayfasi.py` | Test görüntülerini küçük resim ızgaralarına dizer (kişisel veri kontrolü için). |

## Ortam

- Windows 11 + WSL2 (Ubuntu 22.04), NVIDIA RTX 4060 Laptop GPU (8 GB).
- T3'ün `edgeai-tensorlab` fork'u ve onun distrobox konteyneri (TI edgeai-modelmaker, edgeai-mmdetection, TIDL araçları 11_00_00). Konteyner içinde proje klasörü `/home/workdir` olarak görünür; config dosyalarındaki yollar bu yüzden `/home/workdir/...` ile başlar.
- PyTorch 2.4 (CUDA 12.4), mmcv 2.2 (cu121/torch2.4 hazır paketi), onnxruntime_tidl 1.15.0 (TI'ın x86 paketi).
- Kurulumda karşılaşılan ve düzeltilen noktalar: GPU'lu PyTorch + CPU'da TIDL araçları için `setup_gpu.sh`'ın kopyası kullanıldı; TIDL araç arşivinin açılması için `tarfile` filtresi `tar` yapıldı; WSL'de CUDA için `LD_LIBRARY_PATH`'e `/usr/lib/wsl/lib` eklendi; pip'in kurduğu genel `onnxruntime` kaldırılıp yalnızca TI'ın `onnxruntime_tidl` paketi bırakıldı (ikisi bir aradayken derleme boş çıktı üretiyordu).

## 1. Veri

[D-Fire](https://github.com/gaiasd/DFireDataset) indirilip şu düzende açılır: `datasets/dfire/{train,test}/{images,labels}` (train 17.221, test 4.306 görüntü).

```bash
# YOLO -> COCO: dfire/annotations/instances_train.json (D-Fire train) ve instances_val.json (D-Fire test)
python3 training/yolo2coco.py datasets/dfire

# D-Fire train'i %90 eğitim / %10 doğrulama olarak böl (seed 0)
python3 training/split_coco.py \
  --giris datasets/dfire/annotations/instances_train.json \
  --egitim-cikti datasets/dfire_full/annotations/instances_train.json \
  --dogrulama-cikti datasets/dfire_full/annotations/instances_val.json

# Görüntüleri kopyalamadan bağla (her iki bölüm de D-Fire train görüntülerini kullanır)
ln -s ../dfire/train/images datasets/dfire_full/train
ln -s ../dfire/train/images datasets/dfire_full/val
```

Sonuç: eğitim 15.499 görüntü, doğrulama 1.722 görüntü. D-Fire **test** bölümü eğitimde ve doğrulamada kullanılmaz; yalnızca `test-seti/` buradan üretilir.

## 2. Eğitim

Konteyner içinde, `edgeai-modelmaker` klasöründen. Veri seti hazır olduğu için config'de `dataset: enable: False`; ModelMaker veriyi `data/projects/dfire_full/dataset` altında arar, bu yüzden bir bağlantı verilir:

```bash
ln -s /home/workdir/datasets/dfire_full data/projects/dfire_full/dataset
./run_modelmaker.sh AM67A /home/workdir/configs/config_egitim.yaml
```

COCO'da eğitilmiş `yolox_tiny_lite_416x416` ağırlıklarından başlanır (transfer learning), sınıf başlığı 2 sınıfa (duman, ateş) indirilir. 30 epoch ~2 saat 20 dakika sürdü; son doğrulama mAP@0.5 = 0,729. Eğitim sonunda model ONNX olarak dışa aktarılır.

## 3. 16-bit derleme

Eğitilmiş modelin klasörü yeni bir çalıştırma adına kopyalanır ve yalnızca derleme yapılır:

```bash
mkdir -p data/projects/dfire_full/run/20261218-16bit/yolox_tiny_lite
cp -r data/projects/dfire_full/run/<egitim-calistirmasi>/yolox_tiny_lite/training data/projects/dfire_full/run/20261218-16bit/yolox_tiny_lite/
./run_modelmaker.sh AM67A /home/workdir/configs/config_derleme_16bit.yaml
```

- `tensor_bits: 16`: 8-bit'e göre test setinde +2,7 puan mAP@0.5; NPU'da ~29 ms/görüntü.
- `detection_threshold: 0.05`: TIDL eşik ve NMS'i de NPU'da yapar ve eşiği derlemede modele gömer. Varsayılan 0,3 ile düşük skorlu tahminler hiç üretilmediği için mAP düşük ölçülüyordu.
- `num_frames: 100`: ModelMaker'ın derleme sonrası kendi doğruluk ölçümünü kısa tutmak için. Not: yalnız-derleme modunda ModelMaker bu ölçümde %0 raporladı; model bozuk değildi. Doğruluk `src/degerlendir.py` ile ölçüldü.

Çıktı paketinin (`compilation/pkg/*.tar.gz`) içeriği takım klasöründeki `model/` klasörüdür: `model/model/model.onnx` ve `model/artifacts/` (derlenmiş NPU ağı). Derlemenin tek TIDL alt grafiği ürettiği (`num_subgraphs: 1`), yani modelin tamamının hızlandırıcıda çalıştığı derleme raporunda görülür.

## 4. Test seti

```bash
python3 training/hazirla_test_seti.py --kaynak datasets/dfire/test --hedef test-seti --sayi 500 \
  --haric training/test_seti_haric.txt
# kişisel veri kontrolü için küçük resim sayfaları (OpenCV gerekir)
python3 training/kontak_sayfasi.py --goruntuler test-seti/goruntuler --cikti /tmp/kontrol
```
