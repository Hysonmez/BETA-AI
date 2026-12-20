#!/usr/bin/env bash
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"

mkdir -p "$CIKTI_DIZINI"

python3 src/degerlendir.py \
  --test-seti "$TEST_SETI" \
  --sonuc "$CIKTI_DIZINI/sonuc.json"
