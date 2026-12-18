#!/bin/bash
# İki modeli sırayla eğitir (TI edgeai-mmdetection r11.0, YOLOX-tiny-lite).
# Ortam: Ubuntu 22.04, /root/egitim venv (torch 2.4.0, mmcv 2.2.0, mmdet 3.3.0 TI sürümü).
# Kullanım: bash egit.sh [direk|izolator|hepsi]
set -e
BURASI="$(cd "$(dirname "$0")" && pwd)"
export TENSORLAB=${TENSORLAB:-/root/edgeai-tensorlab}
export HATTAT_VERI=${HATTAT_VERI:-/root/hattat/veri}
export HATTAT_ONEGITIM=${HATTAT_ONEGITIM:-/root/hattat/onegitim}
CIKIS=${HATTAT_EGITIM:-/root/hattat/egitim}
source /root/egitim/bin/activate
cd "$TENSORLAB/edgeai-mmdetection"
for m in ${1:-hepsi}; do
  if [ "$m" = "hepsi" ]; then set -- direk izolator; else set -- "$m"; fi
  for model in "$@"; do
    echo "=== $model başladı $(date +%T)"
    python tools/train.py "$BURASI/yolox_tiny_lite_$model.py" --work-dir "$CIKIS/$model"
    echo "=== $model bitti $(date +%T)"
  done
done
