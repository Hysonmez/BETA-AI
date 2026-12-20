#!/usr/bin/env bash
set -euo pipefail
: "${TAKIM_DIZINI:?TAKIM_DIZINI gerekli}"
: "${TEST_SETI:?TEST_SETI gerekli}"
: "${CIKTI_DIZINI:?CIKTI_DIZINI gerekli}"
exec python3 "$TAKIM_DIZINI/src/degerlendir_tam.py" \
    --test-seti "$TEST_SETI" --sonuc "$CIKTI_DIZINI/sonuc.json" "$@"
