# Eğitim ve TIDL Derleme Adımları

Bu klasör, düşük ışık görüntü iyileştirme modelinin (`ZeroDCEPlusPlus`) mimari tanımını ve T3-GEM-01 (TIDL NPU) için derleme adımlarını içerir.

## 1. Model Mimarisi (`model.py`)

- **Temel yapı:** Zero-DCE++ (Li et al., TPAMI 2021) tabanlı, sıfırdan PyTorch ile yazılmış hafif evrişim ağı (`num_channels=32`, `scale_factor=2`, `num_iterations=8`).
- **Hibrit çıkarım tasarımı:** Eğri haritasını (`A`, 3 kanal, `[-1, 1]`) üreten 7 katmanlı `DepthwiseSeparableConv` gövdesi `512x384` girişle `hib.onnx` olarak dışa aktarılır ve 24/24 düğümün tamamı TIDL NPU üzerinde çalışır. 8 adımlı eğri iyileştirme denklemi ($I_n = I_{n-1} + A(I_{n-1}^2 - I_{n-1})$) çalışma çözünürlüğünde CPU üzerinde 1024 seviyeli LUT ile uygulanır.

## 2. Eğitim Ayarları

- **Ortam:** Kaggle, NVIDIA Tesla T4 GPU
- **Veri seti:** 510 eğitim çifti, 63 doğrulama çifti (eşleştirilmiş karanlık–aydınlık görüntüler)
- **Eğitim çözünürlüğü:** `640x480`
- **Süre ve hiperparametreler:** 150 epoch (~40 dakika), `channels=32`, `scale_factor=2`, `normal_prob=0.25`, `w_exp=0.1`

## 3. TIDL NPU (INT8) Derleme Adımları

Model, Ubuntu ana bilgisayarda TI `edgeai-tensorlab` / `gemstone-edgeai` geliştirme ortamında 8-bit (INT8) nicemleme ve 45 karanlık kalibrasyon görüntüsü (30 eğitim veri setinden, 15 kamera çekimi) kullanılarak derlenmiştir:

```bash
cd ~/edgeai-tensorlab
devbox shell
distrobox enter gemstone-edgeai
source /home/workdir/.venv/.edgeai/bin/activate

export TIDL_TOOLS_PATH=/home/workdir/tidl_tools_0606/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH

mkdir -p /home/workdir/fin384k/artifacts
MODEL_ONNX=/home/workdir/fin384k/hib.onnx H=384 W=512 OUT=/home/workdir/fin384k \
  CALIB_DIR=/home/workdir/kalib4 NUM_CALIB=45 \
  python3 -u /home/workdir/tidl_test.py compile
