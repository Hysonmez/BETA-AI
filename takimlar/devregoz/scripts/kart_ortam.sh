#!/usr/bin/env bash
# Board environment report (run as root on O1: sudo su; bash scripts/kart_ortam.sh [model/manifest.json]).
# Loads /opt/t3-edgeai-env and checks numpy, cv2, onnxruntime + TIDL provider and, if given, opens the
# real model with TIDL in the SAME process. Exit 0 only if every check passes.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "HATA: root gerekli (sudo su)" >&2; exit 1; }
# shellcheck disable=SC1091
source /opt/t3-edgeai-env
T="$(cd "$(dirname "$0")/.." && pwd)"
echo "== sistem"; uname -a; grep PRETTY_NAME /etc/os-release
echo "== paketler"; dpkg-query -W t3-gem-o1-edgeai t3-edgeai-dev arm-tidl-j722s t3-onnxruntime || true
echo "== overlay"; grep '^overlays=' /boot/uEnv.txt
echo "== araçlar"; for c in git ip unshare v4l2-ctl gst-launch-1.0; do printf '%s: %s\n' "$c" "$(command -v "$c" || echo YOK)"; done
echo "== sıcaklık"; for z in /sys/class/thermal/thermal_zone*; do echo "$(cat "$z/type") $(cat "$z/temp")"; done
echo "== python"
PYTHONPATH="$T/src" python3 - "${1:-}" <<'PY'
import sys
import numpy, cv2, onnxruntime as ort
print("numpy", numpy.__version__, "cv2", cv2.__version__, "ort", ort.__version__, ort.get_available_providers())
assert "TIDLExecutionProvider" in ort.get_available_providers(), "TIDLExecutionProvider yok"
if sys.argv[1]:
    from devregoz import manifest
    from devregoz.runtime import Runtime
    m = manifest.load(sys.argv[1])
    rt = Runtime(m, "tidl")
    print("model", m.model_id, "providers", rt.active, "net_header", rt.net_header)
    rt.close()
print("OK kart_ortam")
PY
