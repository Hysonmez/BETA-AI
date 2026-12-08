#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
exec python3 src/degerlendir.py --model model/perch-v2 --test-seti "$TEST_SETI" --cikti "$CIKTI_DIZINI"
