#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${PYTHON:=python3}"
sha256sum -c sha256.txt >/dev/null
mkdir out
failed=0
for engine in cpu tidl16 tidl8; do
    log=out/$engine.log
    if "$PYTHON" -B verify_ti16.py "$engine" extra9 out >"$log" 2>&1; then
        grep -E 'Offloaded Nodes|VALIDATED' "$log" | cut -c1-125 || :
    else
        echo "FAILED $engine"
        tail -8 "$log"
        failed=1
    fi
done
tar -czf verify16-output.tgz out
exit "$failed"
