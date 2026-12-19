#!/bin/bash
# Önceki sonuçları korumak için her deney ayrı bir dizinde çalışır.
set -euo pipefail
cd "$(dirname "$0")"
image=puhu-tidl:11.0.6
docker build -t "$image" .
run=$(mktemp -d "$PWD/run-XXXXXXXX")
echo "Deney dizini: $run"
docker run --rm --network none --shm-size=2g --user "$(id -u):$(id -g)" \
    -v "$run:/work" "$image" bash -ec '
    gate0_model.py
    derle.py --model gate0/model.onnx --cikti gate0/artifacts \
        --kalibrasyon gate0/kalibrasyon.npy --bit 8
    echo "compile exit=$?"
    mv gate0/artifacts/tempDir tempDir
    ls -l gate0/artifacts
' 2>&1 | tee "$run/gate0.log"
