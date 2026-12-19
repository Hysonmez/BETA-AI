#!/usr/bin/env bash
set -euo pipefail

python3 "$TAKIM_DIZINI/src/degerlendir.py" \
  --model-dizini "$TAKIM_DIZINI/model" \
  --test-seti "$TEST_SETI" \
  --sonuc "$CIKTI_DIZINI/sonuc.json"