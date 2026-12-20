#!/usr/bin/env bash
set -euo pipefail

mkdir -p "$CIKTI_DIZINI"

python3 "$TAKIM_DIZINI/src/degerlendir.py" \
    --test-seti "$TEST_SETI" \
    --sonuc "$CIKTI_DIZINI/sonuc.json"