#!/bin/bash
set -euo pipefail

TEAM="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
for python in "${YOUTHX_PYTHON:-python3}" /usr/bin/python3; do
    if "$python" -c 'import numpy; from PIL import Image' 2>/dev/null; then
        exec "$python" "$TEAM/training/mac_sim.py" "$@"
    fi
done
printf '%s\n' 'Simülasyon için NumPy ve Pillow kurulu bir Python 3 gerekli. README.md dosyasındaki Mac kurulumuna bakın.' >&2
exit 1
