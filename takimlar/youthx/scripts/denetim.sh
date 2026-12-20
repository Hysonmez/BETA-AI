#!/usr/bin/env bash
set -euo pipefail

team=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
for arg; do
    case "$arg" in
        --demo|--help|-h) demo=1 ;;
    esac
done
if [[ -z "${demo:-}" ]]; then
    make -C "$team" camera
    runtime="$team/runs/deneme-v2/runs/arm64-python"
    if [[ -d "$runtime" && "$(uname -m)" == aarch64 ]]; then
        export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
        export OPENBLAS_NUM_THREADS=1
    fi
    if [[ -f "$team/runs/operator-gain" ]]; then
        gain=$(<"$team/runs/operator-gain")
        [[ "$gain" =~ ^[0-9]{1,3}$ ]] && (( 10#$gain <= 978 )) || exit 2
        v4l2-ctl -d /dev/v4l-imx477-subdev0 --set-ctrl="analogue_gain=$gain"
    fi
fi
export PYTHONPATH="$team/src${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m youthx.operator_gui --generic-defects "$@"
