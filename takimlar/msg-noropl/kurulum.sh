#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
python3 -B -c 'import cv2,numpy,onnxruntime as o;print(o.get_available_providers())'
if command -v gcc >/dev/null; then
 gcc -O3 -ffp-contract=off -shared -fPIC src/edge.c -o src/edge.so
fi
