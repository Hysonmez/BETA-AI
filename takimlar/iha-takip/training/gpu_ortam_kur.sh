#!/usr/bin/env bash
# GPU egitim ortami (WSL Ubuntu 22.04, RTX 50xx / Blackwell, sm_120).
#
# TI'in egitim ortami torch 2.4'e sabit; o surumde Blackwell cekirdegi yok, bu yuzden
# egitim CPU'ya dusuyor. Burada AYNI TI kaynak agaci (edgeai-mmdetection r11) torch
# 2.7.1+cu128 ile kullaniliyor. mmcv yalniz CPU islemleriyle derleniyor: egitim
# tamamen torch'ta, mmcv islemlerinden yalniz NMS dogrulamada gerekiyor ve
# iha_yamalar.py onu torchvision'in GPU NMS'ine yonlendiriyor.
#
# Kullanim:
#   bash gpu_ortam_kur.sh paket     # sanal ortam + torch + diger paketler
#   bash gpu_ortam_kur.sh mmcv      # mmcv 2.2.0 derlemesi (bellek ister)
set -euo pipefail
ASAMA=${1:-paket}
VENV=${VENV:-/root/egitim_gpu}
DONMUS=${DONMUS:-/root/iha/cpu_venv_freeze.txt}

if [ "$ASAMA" = "paket" ]; then
    python3 -m venv "$VENV"
    source "$VENV/bin/activate"
    pip install -q -U pip wheel "setuptools==60.2.0"
    pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
    # CPU egitim ortamindaki paketlerin aynisi (torch, mmcv ve TI kaynaklari haric)
    pip install -q --no-deps -r "$DONMUS"
    pip install -q --no-deps torchinfo==1.8.0
    python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
fi

if [ "$ASAMA" = "mmcv" ]; then
    source "$VENV/bin/activate"
    mkdir -p /root/src && cd /root/src
    [ -f mmcv-2.2.0.tar.gz ] || pip download -q --no-deps --no-binary :all: mmcv==2.2.0 -d .
    rm -rf mmcv-2.2.0 && tar xzf mmcv-2.2.0.tar.gz && cd mmcv-2.2.0
    # GPU gorunurse setup.py CUDA derlemesi secer (nvcc yok); derleme sirasinda gizle
    CUDA_VISIBLE_DEVICES="" MMCV_WITH_OPS=1 MAX_JOBS=${MAX_JOBS:-8} \
        pip install -q --no-build-isolation --no-deps .
    cd / && python -c "import mmcv, mmcv.ops; print('mmcv', mmcv.__version__, 'ops tamam')"
fi
