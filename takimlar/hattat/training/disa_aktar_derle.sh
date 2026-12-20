#!/bin/bash
# Eğitilmiş modelleri ONNX + prototxt olarak dışa aktarır (TI torch2onnx, sabit giriş) ve AM67A için
# TIDL ile derler. Çıktı: <hattat>/model/{direk,izolator}/{model.onnx,model.prototxt,artifacts/}
# Kalibrasyon eğitim görüntüleriyle yapılır (izolatör için eğitim karoları; karolar çıkarımdaki
# 1024x576 -> 640x360 kırpmasıyla aynıdır).
# Kullanım: bash disa_aktar_derle.sh [direk|direk_ince|direk1280] [izolator|izolator_ince]
set -e
BURASI="$(cd "$(dirname "$0")" && pwd)"
if [ -d "$BURASI/../src" ]; then HATTAT="$(cd "$BURASI/.." && pwd)"; else HATTAT="$(cd "$BURASI/../hattat" && pwd)"; fi
export TENSORLAB=${TENSORLAB:-/root/edgeai-tensorlab}
export HATTAT_VERI=${HATTAT_VERI:-/root/hattat/veri}
export HATTAT_ONEGITIM=${HATTAT_ONEGITIM:-/root/hattat/onegitim}
EGITIM=${HATTAT_EGITIM:-/root/hattat/egitim}
DISA=${HATTAT_DISA:-/root/hattat/disa}
TIDL_DIZIN=${TIDL_DIZIN:-/root/edgeai-tidl-tools}
MODELLER=${*:-direk izolator}

for m in $MODELLER; do
  case $m in
    direk1280) BOYUT="736 1280"; HEDEF=direk; VERI=direk ;;
    direk|direk_ince)        BOYUT="384 640"; HEDEF=direk; VERI=direk ;;
    izolator|izolator_ince)  BOYUT="384 640"; HEDEF=izolator; VERI=izolator ;;
    *) echo "bilinmeyen model: $m"; exit 1 ;;
  esac
  ckpt=$(ls -t "$EGITIM/$m"/best_coco_bbox_mAP_50_epoch_*.pth | head -1)
  echo "=== $m dışa aktarma ($ckpt, giriş $BOYUT) $(date +%T)"
  ( source /root/egitim/bin/activate
    cd "$TENSORLAB/edgeai-mmdetection"
    python tools/torch2onnx.py ../edgeai-mmdeploy/configs/mmdet/detection/detection_onnxruntime_static.py \
      "$BURASI/yolox_tiny_lite_$m.py" "$ckpt" demo/demo.jpg --img-size $BOYUT \
      --work-dir "$DISA/$m" --simplify )
  echo "=== $m TIDL derleme $(date +%T)"
  ( export SOC=am67a
    export TIDL_TOOLS_PATH="$TIDL_DIZIN/tools/AM67A/tidl_tools"
    export LD_LIBRARY_PATH="$TIDL_TOOLS_PATH:$TIDL_TOOLS_PATH/osrt_deps:${LD_LIBRARY_PATH:-}"
    python3 "$BURASI/derle.py" --onnx "$DISA/$m/yolox_tiny_lite_$m.onnx" \
      --prototxt "$DISA/$m/yolox_tiny_lite_$m.prototxt" \
      --kalibrasyon "$HATTAT_VERI/$VERI/train" --cikis "$HATTAT/model/$HEDEF" )
  echo "=== $m bitti $(date +%T)"
done
