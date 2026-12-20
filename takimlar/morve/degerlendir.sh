#!/usr/bin/env bash
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"
exec python3 -B -S src/evaluate.py "${TEST_SETI:-test-seti}" model/forecast.json "${CIKTI_DIZINI:?missing output directory}"
