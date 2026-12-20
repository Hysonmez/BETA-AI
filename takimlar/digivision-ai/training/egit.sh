#!/usr/bin/env bash
# Kullanım: MODEL_BOY=s EPOK=30 VERI_KOK=/yol/veri_hazir [DEVAM=1] bash egit.sh <ağırlık.pth> [batch]
# DEVAM=1: verilen latest_ckpt.pth kaldığı epoktan sürdürülür (optimizer dahil).
set -euo pipefail
BURASI="$(cd "$(dirname "$0")" && pwd)"
YOLOX_KOK="${YOLOX_KOK:-$BURASI/../../ucuncu_taraf/YOLOX}"
export PYTHONPATH="$YOLOX_KOK:$BURASI:${PYTHONPATH:-}"
# torch>=2.6 varsayılanı weights_only=True; YOLOX kayıtları numpy değer içerir (kendi dosyalarımız).
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
exec python "$YOLOX_KOK/tools/train.py" -f "$BURASI/exp_tasit_insan.py" -d 1 -b "${2:-32}" --fp16 -c "$1" ${DEVAM:+--resume}
