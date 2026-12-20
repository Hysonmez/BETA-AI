#!/bin/bash
# Mac launcher for an already provisioned Gemstone. Only updates the panel.
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/gemstone-ekran.command --direct-url >/dev/null
ssh -o BatchMode=yes -o ConnectTimeout=6 gemstone '
    set -eu
    cd ~/youthx-gemstone/takimlar/youthx
    test -c /dev/video-imx477-cam0
    test -s runs/stop-v2/edge.npz
    test -s runs/stop-v2/alarm.onnx
    test -s runs/detect-v2/best.onnx
    grep -q -- "--live" src/camera.c
    panel=src/youthx/operator_gui.py
    stage=$(mktemp -d runs/panel.XXXXXX)
    cat >"$stage/operator_gui.py"
    python3 -m py_compile "$stage/operator_gui.py"
    if pgrep -f "^python3 -m youthx\.operator_gui( |$)" >/dev/null; then
        echo "YouthX zaten açık. Güncellemeyi uygulamak için denetimi bitirip YouthX penceresini kapattıktan sonra tekrar çalıştırın."
        exit 0
    fi
    cp "$panel" "$stage/previous.py"
    cp "$stage/operator_gui.py" "$panel"
    export DISPLAY=:1
    unset PYTHONPATH
    nohup ./scripts/denetim.sh >"$stage/live.log" 2>&1 </dev/null &
    pid=$!
    echo "Günlük dosyası $stage/live.log"
    for i in $(seq 1 35); do
        sleep 1
        if ! kill -0 "$pid" 2>/dev/null; then
            tail -15 "$stage/live.log"
            cp "$stage/previous.py" "$panel"
            echo "Panel başlatılamadı. Önceki sürüm geri yüklendi."
            exit 1
        fi
        if grep -Eq "Edge .* #[1-9]" "$stage/live.log"; then break; fi
    done
    tail -6 "$stage/live.log"
' <src/youthx/operator_gui.py
exec scripts/gemstone-ekran.command
