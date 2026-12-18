#!/usr/bin/env bash
# Live demo on the board: picture on the HDMI monitor, operated with the USB keyboard (or this terminal).
#   sudo ./demo.sh                              extra live.py options may follow, e.g.
#   sudo ./demo.sh --monitor-mode 1920x1080     fixed resolution (key M switches while running)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
[ "$(id -u)" = 0 ] || { echo "sudo ile calistirin: sudo ./demo.sh" >&2; exit 1; }

# the camera, the accelerator and the monitor serve one program at a time
if pgrep -f "src/(live|evaluate|benchmark|monitor_test)\.py" > /dev/null; then
    echo "Kamera/hizlandirici baska bir programda acik:" >&2
    pgrep -af "src/(live|evaluate|benchmark|monitor_test)\.py" >&2
    echo "Once onu kapatin (Esc iki kez ya da Ctrl+C)." >&2
    exit 1
fi

echo "Saglam urunu goruntunun ortasina koyun; ~20 saniye dokunmayin."
exec python3 -u src/live.py --model model "$@"
