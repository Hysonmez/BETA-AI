#!/usr/bin/env bash
set -euo pipefail

team=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
input=${TEST_SETI:-"$team/test-seti"}
output=${CIKTI_DIZINI:-"$team/runs/evaluation"}

# The synthetic development set runs offline on the CPU. A real jury set defaults to TIDL.
if [[ -f "$input/sentetik-demo.json" ]]; then
    backend=${YOUTHX_BACKEND:-numpy}
else
    backend=${YOUTHX_BACKEND:-tidl}
fi
model="$team/model/baseline.onnx"
if [[ "$backend" == numpy ]]; then model="$team/model/baseline.npz"; fi
export PYTHONPATH="$team/src${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m youthx.evaluate --test-seti "$input" --sonuc "$output/sonuc.json" \
    --backend "$backend" --model "$model" --artifacts "${YOUTHX_TIDL_ARTIFACTS:-$team/model/tidl}"
