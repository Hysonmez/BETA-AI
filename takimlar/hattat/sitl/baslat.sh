#!/bin/bash
# O1 üzerinde ArduPlane SITL (gerçek ArduPilot kodu, benzetilmiş uçak fiziği) başlatır.
# arduplane ikilisi O1 için aarch64'e derlenir (bkz. sitl/README.md); bu klasöre kopyalanır.
#   SERIAL0 tcp:5760          -> yer istasyonu (SSH tüneliyle dizüstündeki Mission Planner/MAVProxy);
#                                bağlantı beklemez (varsayılan "tcp:0:wait" SITL'i yer istasyonu gelene dek durdurur)
#   SERIAL1 tcp:5762          -> karar katmanının MAVLink komutları (src/canli.py --mavlink tcp:127.0.0.1:5762)
#   SERIAL2 tcp:5763          -> döngü ölçümü (sitl/dongu_olc.py)
#   (SERIAL1/2 SITL varsayılanıdır; ArduPilot SITL "udpin:" biçimini tanımaz)
set -e
cd "$(dirname "$0")"
EV=${EV:-41.3610,36.2290,20,0}   # Samsun kıyısı (benzetim ev konumu)
exec ./arduplane --model quadplane-tilttri --speedup 1 -I0 --home "$EV" \
  --defaults quadplane.parm,quadplane-tilttri.parm,hattat.parm \
  --serial0 tcp:0
