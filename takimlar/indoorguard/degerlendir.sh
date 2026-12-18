#!/usr/bin/env bash
# IndoorGuard -- T3 Gemstone Challenge degerlendirme betigi.
# Test seti uzerinde modeli calistirir ve $CIKTI_DIZINI/sonuc.json yazar.
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/sonuclar}"
export TAKIM_DIZINI TEST_SETI CIKTI_DIZINI

mkdir -p "$CIKTI_DIZINI"
cd "$TAKIM_DIZINI"

python3 src/degerlendir.py \
  --config "$TAKIM_DIZINI/configs/eval.tidl.yaml" \
  --test-seti "$TEST_SETI" \
  --sonuc "$CIKTI_DIZINI/sonuc.json"
