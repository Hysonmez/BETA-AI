#!/usr/bin/env bash
# PC'de (GPU) temel çizgi: öğretmen damıtma (bir kez) + PCB1 EfficientAD-S + ONNX.
#   VERI=/veri/visa bash pcb_temel.sh            # tam (öğretmen ~1-2 sa, PCB1 ~1 sa, RTX sınıfı GPU tahmini)
#   VERI=... HIZLI=1 bash pcb_temel.sh            # 2000 + 5000 adım, ~15 dk
set -euo pipefail
cd "$(dirname "$0")"
VERI=${VERI:?VisA kökü}
C=${CIKTI:-ciktilar}
if [ "${HIZLI:-0}" = 1 ]; then OA=2000; EA=5000; else OA=20000; EA=70000; fi
[ -f "$C/ogretmen/ogretmen_pdn_s.pth" ] || python ogretmen_damit.py --veri "$VERI" --cikti "$C/ogretmen" --adim $OA
for kat in ${KATEGORILER:-pcb1}; do
  python egit.py --veri "$VERI" --kategori "$kat" --ogretmen "$C/ogretmen/ogretmen_pdn_s.pth" \
    --cikti "$C/$kat" --adim $EA
  python ../donusum/onnx_aktar.py --model "$C/$kat/efficientad_s.pth" --cikti "$C/$kat/efficientad_s.onnx"
done
