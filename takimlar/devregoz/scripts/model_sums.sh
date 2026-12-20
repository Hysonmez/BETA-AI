#!/usr/bin/env bash
# Regenerate model/SHA256SUMS after placing model.onnx, model.prototxt and artifacts/ (host or board).
set -euo pipefail
cd "$(dirname "$0")/../model"
find model.onnx model.prototxt artifacts -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
cat SHA256SUMS
