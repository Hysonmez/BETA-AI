#!/usr/bin/env bash
# SkyGuard-RL web arayüzü. Tarayıcıda: http://192.168.7.2:8080/
#   ./arayuz.sh                 # TIDL için root gerekir; root değilse CPU ile çalışır
#   sudo ./arayuz.sh            # TIDL (C7x) ile
#   ./arayuz.sh --port 8081 --kaynak ~/Videos/ihavideo.mp4
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
if [ -f /opt/t3-edgeai-env ]; then
    # shellcheck disable=SC1091
    source /opt/t3-edgeai-env >/dev/null
fi
if [ "$(id -u)" != "0" ]; then
    echo "UYARI: root değil. TIDL hızlandırıcısı /dev/mem ister; CPU ile çalışılacak (yaklaşık 1 kare/sn)."
    echo "       TIDL için: sudo ./arayuz.sh"
fi
exec python3 arayuz/sunucu.py "$@"
