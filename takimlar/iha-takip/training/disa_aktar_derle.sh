#!/usr/bin/env bash
# Eğitilmiş YOLOX-lite'ı ONNX + prototxt olarak dışa aktarır (TI torch2onnx, sabit giriş) ve
# AM67A için TIDL ile derler. Çıktı: ../model/dedektor/{model.onnx, model.prototxt, artifacts/}
# Kullanım: bash disa_aktar_derle.sh <yapilandirma.py> <kontrol_noktasi.pth> <giris_boyu>
#   ör. bash disa_aktar_derle.sh yolox_s_lite_iha.py .../best_coco_bbox_mAP_50_epoch_30.pth 640
#   TI'ın train.py'siyle (lite dönüşümüyle) eğitilen model için: FOCUS_ESDEGER=0
set -euo pipefail
BURASI="$(cd "$(dirname "$0")" && pwd)"
YAPI=$1; CKPT=$2; BOY=${3:-640}
export TENSORLAB=${TENSORLAB:-/root/edgeai-tensorlab}
export IHA_VERI=${IHA_VERI:-/root/iha/veri}
export IHA_ONEGITIM=${IHA_ONEGITIM:-/root/iha/onegitim}
DISA=${IHA_DISA:-/root/iha/disa/$(basename "$YAPI" .py)}
TIDL_DIZIN=${TIDL_DIZIN:-/root/edgeai-tidl-tools}
CIKIS=${IHA_MODEL:-$BURASI/../model/dedektor}
AD=$(basename "$YAPI" .py)

echo "=== dışa aktarma ($CKPT, giriş ${BOY}x${BOY}) $(date +%T)"
( source /root/egitim/bin/activate
  export PYTHONPATH="$BURASI:${PYTHONPATH:-}"
  cd "$TENSORLAB/edgeai-mmdetection"
  # TI'ın lite dönüşümüyle eğitilmeyen modelde (egit_win.py) Focus birebir eşdeğer 6x6 evrişime çevrilir
  if [ "${FOCUS_ESDEGER:-1}" = 1 ]; then ARAC="$BURASI/disa_aktar_s.py"; else ARAC=tools/torch2onnx.py; fi
  python "$ARAC" ../edgeai-mmdeploy/configs/mmdet/detection/detection_onnxruntime_static.py \
    "$BURASI/$YAPI" "$CKPT" demo/demo.jpg --img-size "$BOY" "$BOY" --work-dir "$DISA" --simplify )

echo "=== TIDL derleme $(date +%T)"
( export SOC=am67a
  export TIDL_TOOLS_PATH="$TIDL_DIZIN/tools/AM67A/tidl_tools"
  export LD_LIBRARY_PATH="$TIDL_TOOLS_PATH:$TIDL_TOOLS_PATH/osrt_deps:${LD_LIBRARY_PATH:-}"
  python3 "$BURASI/derle.py" --onnx "$DISA/$AD.onnx" --prototxt "$DISA/$AD.prototxt" \
    --kalibrasyon "$IHA_VERI/val" --cikis "$CIKIS" )
echo "=== bitti $(date +%T)"
