#!/bin/sh
# Place next to the existing archive_ti16.py and signed-off test files.
set -eu
test "$#" -eq 2
case "$1" in a|b) ;; *) exit 2 ;; esac
project=$(cd "$2" && pwd -P)
test -f "$project/training/extra16.py"
test -f "$project/training/cuts16.py"
test -f "$project/docs/v16/cuts.json"
test -f "$project/docs/v16/extra/extra16-source.json"
test -f "$project/docs/v16/extra/extra16-zenodo18390431.npz"
cd "$(dirname "$0")"
export PYTHONPATH="$project" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${PYTHON:=python3}"
umask 077
sha256sum -c sha256.txt >/dev/null
sha256sum -c margin_ti16.sha256 >/dev/null
out="result-margin-$1"
test ! -e "$out"
if ! "$PYTHON" -B margin_ti16.py "$1" > "$out.log" 2>&1; then
    tail -12 "$out.log"
    exit 1
fi
grep -E 'Offloaded Nodes|MARGIN_OK' "$out.log"
grep -Eq 'Offloaded Nodes[[:space:]]*-[[:space:]]*10,[[:space:]]*Total Nodes[[:space:]]*-[[:space:]]*10' "$out.log"
mv "$out.log" "$out/run.log"
tar -czf "$out.tgz" "$out"
echo "RESULT $out.tgz"
