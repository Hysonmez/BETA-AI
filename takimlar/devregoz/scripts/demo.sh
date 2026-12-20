#!/usr/bin/env bash
# Live demo on O1 (root shell after `sudo su`). Examples:
#   bash scripts/demo.sh --kamera /dev/v4l/by-id/<id>-video-index0       # USB camera
#   bash scripts/demo.sh --kaynak goruntu --goruntu ~/devregoz-gorseller                 # still images, no camera
# Viewer: on the PC run `ssh -N -L 127.0.0.1:8080:127.0.0.1:8080 o1`, then open http://127.0.0.1:8080/
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "HATA: root gerekli (sudo su)" >&2; exit 1; }
# shellcheck disable=SC1091
source /opt/t3-edgeai-env
T="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$T/src"
exec python3 -m devregoz.demo "$@"
