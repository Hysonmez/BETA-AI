# Eğitim ve TIDL Derleme Adımları

Bu klasör, düşük ışık görüntü iyileştirme modelinin eğitim parametrelerini ve T3 Gemstone O1 için TIDL derleme adımlarını içerir. Eğitim ve dışa aktarım adımları geliştirme ortamında çalıştırılmış olup, repoda mimari tanımı (`model.py`) ve TIDL derleme betiği (`tidl_test.py`) paylaşılmıştır.

## 1. Model Mimarisi

- **Temel yapı:** Zero-DCE++ yaklaşımına göre PyTorch ile sıfırdan geliştirilmiş, 7 katmanlı derinlemesine ayrılabilir evrişim bloklarına ve 32 kanala sahip hafif evrişim ağı. Model giriş boyutu `512×384` RGB, çalışma çözünürlüğü `640×480`.
- **Hibrit çıkarım:** Eğri haritasını üreten sinir ağı gövdesi `512x384` girişle `hib.onnx` olarak dışa aktarılır ve 24 düğümün tamamı tek alt grafik hâlinde TIDL derin öğrenme hızlandırıcısında çalışır. 8 adımlı eğri iyileştirme işlemi çalışma çözünürlüğünde CPU üzerinde 1024 seviyeli arama tablosu ile uygulanır.

## 2. Veri Hazırlama ve Eğitim

- **Ortam:** Kaggle, NVIDIA Tesla T4 GPU
- **Veri seti:** dHash tabanlı benzerlik elemesi ile seçilmiş 510 eğitim ve 63 doğrulama çifti
- **Eğitim çözünürlüğü:** `640x480`
- **Hiperparametreler:** 150 epoch, `batch_size=8`, `lr=2e-4`, `channels=32`, `scale_factor=2`, `normal_prob=0.25`
- **Hibrit kayıp ağırlıkları:** `w_l1=10.0`, `w_ssim=2.0`, `w_spa=1.0`, `w_exp=0.1`, `w_col=0.5`, `w_tv=200.0`

Eğitimde kullanılan çalıştırma komutu:

```bash
python3 train.py \
  --data-dir clean_dataset/train/low \
  --high-dir clean_dataset/train/high \
  --val-dir clean_dataset/val/low \
  --val-high-dir clean_dataset/val/high \
  --output-dir egitim_final \
  --epochs 150 \
  --batch-size 8 \
  --lr 2e-4 \
  --width 640 \
  --height 480 \
  --channels 32 \
  --scale-factor 2 \
  --normal-prob 0.25 \
  --w-l1 10.0 \
  --w-ssim 2.0 \
  --w-spa 1.0 \
  --w-exp 0.1 \
  --w-col 0.5 \
  --w-tv 200.0 \
  --cache-ram
```

## 3. ONNX Dönüşümü ve TIDL INT8 Derleme Adımları

Eğitim çıktısı olan `best_final.pth` ağırlıkları, Ubuntu ortamında TI `edgeai-tensorlab` geliştirme konteyneri içinde sabit `512x384` girişle `hib.onnx` biçimine dönüştürülmüş, ardından bu klasördeki `tidl_test.py` betiği ile 8-bit nicemleme ve 45 karanlık kalibrasyon görüntüsü (30 eğitim setinden, 15 kamera çekimi) kullanılarak TIDL için derlenmiştir:

```bash
cd ~/edgeai-tensorlab
devbox shell
distrobox enter gemstone-edgeai
source /home/workdir/.venv/.edgeai/bin/activate

# 1. PyTorch (.pth) -> ONNX (.onnx) donusumu
cd /home/workdir && mkdir -p /home/workdir/fin384
PTH=/home/workdir/best_final.pth H=384 W=512 OUT=/home/workdir/fin384 python3 hib_export.py

# 2. TIDL INT8 derleme
mkdir -p /home/workdir/fin384k/artifacts
cp /home/workdir/fin384/hib.onnx /home/workdir/fin384k/

export TIDL_TOOLS_PATH=/home/workdir/tidl_tools_0606/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH

MODEL_ONNX=/home/workdir/fin384k/hib.onnx H=384 W=512 OUT=/home/workdir/fin384k \
  CALIB_DIR=/home/workdir/kalib4 NUM_CALIB=45 \
  python3 -u tidl_test.py compile
```

Üretilen `hib.onnx` ve `artifacts/` dosyaları `../model/` klasörüne yerleştirilmiştir.