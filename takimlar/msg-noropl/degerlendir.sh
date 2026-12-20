#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check SHA256SUMS
exec python3 -Bu src/noropl.py
