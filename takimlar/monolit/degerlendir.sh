#!/usr/bin/env bash
set -euo pipefail
export TAKIM_DIZINI="${TAKIM_DIZINI:-$PWD}"
export TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
: "${CIKTI_DIZINI:?Çıktı dizinini belirtin}"
python3 -u "$TAKIM_DIZINI/src/degerlendir.py"
