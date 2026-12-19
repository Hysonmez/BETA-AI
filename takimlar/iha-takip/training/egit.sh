#!/bin/bash
# Havadan havaya IHA modelini egitir (TI edgeai-mmdetection r11.0, YOLOX-tiny-lite 416).
# Ortam: Ubuntu 22.04, /root/egitim venv (torch 2.4.0 CPU, mmcv 2.2.0, mmdet 3.3.0 TI surumu).
set -e
BURASI="$(cd "$(dirname "$0")" && pwd)"
export TENSORLAB=${TENSORLAB:-/root/edgeai-tensorlab}
export IHA_VERI=${IHA_VERI:-/root/iha/veri}
export IHA_ONEGITIM=${IHA_ONEGITIM:-/root/hattat/onegitim}
CIKIS=${IHA_EGITIM:-/root/iha/egitim}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
source /root/egitim/bin/activate
cd "$TENSORLAB/edgeai-mmdetection"
echo "=== iha egitimi basladi $(date +%T)"
python tools/train.py "$BURASI/yolox_tiny_lite_iha.py" --work-dir "$CIKIS" "$@"
echo "=== iha egitimi bitti $(date +%T)"
