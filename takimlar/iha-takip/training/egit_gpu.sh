#!/usr/bin/env bash
# YOLOX-s-lite egitimi, GPU. Ortam: gpu_ortam_kur.sh (torch 2.7.1+cu128 + TI mmdet r11).
# Kullanim: bash egit_gpu.sh [ek train.py secenekleri]
set -euo pipefail
BURASI=$(cd "$(dirname "$0")" && pwd)
export TENSORLAB=${TENSORLAB:-/root/edgeai-tensorlab}
export IHA_VERI=${IHA_VERI:-/root/iha/veri}
export IHA_ONEGITIM=${IHA_ONEGITIM:-/root/iha/onegitim}
# torch>=2.6 torch.load'u weights_only=True ile cagiriyor; mmengine kontrol noktalari
# numpy nesneleri de iceriyor
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
CIKIS=${IHA_EGITIM:-/root/iha/egitim_s}
source "${VENV:-/root/egitim_gpu}/bin/activate"
export PYTHONPATH="$BURASI:$TENSORLAB/edgeai-mmdetection:$TENSORLAB/edgeai-modeloptimization/torchmodelopt:${PYTHONPATH:-}"
cd "$TENSORLAB/edgeai-mmdetection"
python tools/train.py "$BURASI/yolox_s_lite_iha.py" --work-dir "$CIKIS" --amp "$@"
