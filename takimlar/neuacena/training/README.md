# training/

Modeli sıfırdan eğitmek, ONNX'e çevirmek ve TIDL hızlandırıcısı için derlemek için kullandığımız
betikler. Hepsi kartta değil, bir x86 bilgisayarda (Windows 11 + WSL2 Ubuntu 22.04, Python 3.10,
NVIDIA RTX 5070 Laptop 8 GB) çalıştırıldı. Eğitim verisi bu klasörde yok (ana README'nin "Model"
başlığına bakın).

| Dosya | Ne yapar |
|---|---|
| `yolox_s_lite_t3_rf.py` | Eğitim ayarı (TI edgeai-mmdetection r11.0 `configs_edgeailite/yolox/` altına konur). `load_from = None`: hazır ağırlık yok, sıfırdan eğitim. |
| `kilit.txt` | pip kısıt dosyası: torch 2.7.1+cu128, mmcv 2.2.0, onnx 1.14.0 vb. sürümlerini sabitler. |
| `kontrol_onnx.py` | Dışa aktarılan ONNX'in IR 9 / opset 17 olduğunu ve çalıştığını denetler. |
| `karsilastir_pth_onnx.py` | PyTorch ağırlığı ile ONNX çıktısının aynı olduğunu denetler. |
| `tidl_derle.py` | ONNX + prototxt'yi edgeai-tidl-tools 11_00_06_00 ile AM67A için derler (8 bit, algılama başı 16 bit, 25 kalibrasyon resmi). |
| `tidl_dogrula.py` | Derlenen modeli x86'da TIDL emülasyonuyla çalıştırıp float ONNX ile mAP karşılaştırır. |
| `coco_to_testseti.py` | Roboflow COCO test setini `test-seti/` biçimine (YOLO txt) çevirir. |

## Adımlar (özet)

1. **Ortam:** WSL2 Ubuntu 22.04, `python3 -m venv ~/yolox_env`,
   `pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128`,
   `export PIP_CONSTRAINT=kilit.txt`, `pip install mmengine==0.10.7`, mmcv 2.2.0 kaynak koddan
   (`MMCV_WITH_OPS=1 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="12.0" pip install mmcv==2.2.0 --no-build-isolation`, CUDA 12.8).
2. **TI kodu:** `git clone -b r11.0 https://github.com/TexasInstruments/edgeai-tensorlab.git`;
   `edgeai-mmdetection`, `edgeai-mmdeploy`, `edgeai-modeloptimization/torchmodelopt` klasörlerinde `pip install -e .`
3. **Veri:** Roboflow'dan COCO biçiminde dışa aktarılan set `~/veri_rf/{train,valid,test}/` altına açılır.
4. **Eğitim (150 epoch, ~1 sa 40 dk):**
   ```bash
   cp yolox_s_lite_t3_rf.py ~/edgeai-tensorlab/edgeai-mmdetection/configs_edgeailite/yolox/
   cd ~/edgeai-tensorlab/edgeai-mmdetection
   export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
   python tools/train.py configs_edgeailite/yolox/yolox_s_lite_t3_rf.py --work-dir ~/yolox_runs/s_lite_v1 --amp
   ```
5. **ONNX:**
   ```bash
   python tools/torch2onnx.py ../edgeai-mmdeploy/configs/mmdet/detection/detection_onnxruntime_static.py \
     configs_edgeailite/yolox/yolox_s_lite_t3_rf.py ~/yolox_runs/s_lite_v1/epoch_150.pth \
     demo/demo.jpg --work-dir ~/yolox_runs/s_lite_v1/onnx --simplify
   python3 kontrol_onnx.py ~/yolox_runs/s_lite_v1/onnx/yolox_s_lite_t3_rf.onnx <bir_test_resmi.jpg>
   ```
6. **TIDL derleme** (ayrı venv, `git clone -b 11_00_06_00 https://github.com/TexasInstruments/edgeai-tidl-tools.git`,
   `export SOC=am67a; source ./setup.sh --skip_x86_python_install --skip_cpp_deps --skip_arm_gcc_download --skip_model_optimizer`):
   ```bash
   python3 tidl_derle.py --onnx ~/yolox_runs/s_lite_v1/onnx/yolox_s_lite_t3_rf.onnx \
     --prototxt ~/yolox_runs/s_lite_v1/onnx/yolox_s_lite_t3_rf.prototxt \
     --kalib ~/veri_rf/train --cikti ~/tidl_out/yolox_s_lite
   python3 tidl_dogrula.py --cikti ~/tidl_out/yolox_s_lite --resimler ~/veri_rf/test \
     --ann ~/veri_rf/test/_annotations.coco.json --adet 72
   ```
   Çıktıdaki `model.onnx`, `model.prototxt` ve `artifacts/` içindeki dört dosya, takım klasörünün
   `model/` klasörüne konur (`artifacts/tempDir/` derleme ara dosyalarıdır, kartta gerekmez).
7. **Test seti:** `python3 coco_to_testseti.py --coco ~/veri_rf/test --cikti ../test-seti`
