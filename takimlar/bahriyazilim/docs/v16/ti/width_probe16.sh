#!/bin/sh
# Run only inside the prepared bundle, with the usual T3 ONNX runtime.
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${PYTHON:=python3}"
sha256sum -c sha256.txt >/dev/null
mkdir out
failed=0
for stage in wide tile; do
    for engine in cpu tidl16 tidl8; do
        log="out/$stage-$engine.log"
        if "$PYTHON" -B probe16.py "$stage" "$engine" out >"$log" 2>&1; then
            grep -E 'Offloaded Nodes|PROBE_OK' "$log" | cut -c1-118 || :
        else
            failed=1
            echo "FAILED $stage $engine"
            tail -8 "$log"
        fi
        d=out/verify/$stage
        mkdir -p "$d"
        if "$PYTHON" -B verify_ti16.py "$engine" "$stage" "$d" > "$d/$engine.log" 2>&1; then
            grep -E 'Offloaded Nodes|VALIDATED' "$d/$engine.log" | cut -c1-118 || :
        else
            echo "VALIDATION FAILED $stage $engine"
            tail -6 "$d/$engine.log"
            failed=1
        fi
    done
done
tar -czf probe16-output.tgz out
exit "$failed"
