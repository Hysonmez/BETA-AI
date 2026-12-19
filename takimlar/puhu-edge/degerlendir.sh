#!/usr/bin/env bash
set -euo pipefail
kok="${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
exec python3 "$kok/src/degerlendir.py" --test-seti "${TEST_SETI:-$kok/test-seti}" \
    --sonuc "${CIKTI_DIZINI:-$kok}/sonuc.json" --boru-hatti "$@"
