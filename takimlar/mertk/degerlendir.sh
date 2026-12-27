#!/usr/bin/env bash
# SigmaFOD-TileNPU — Cevrimdisi (unshare --net) degerlendirme betigi
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"

mkdir -p "$CIKTI_DIZINI"

python3 "$TAKIM_DIZINI/src/eval_fod.py" \
  --test-seti "$TEST_SETI" \
  --model-dir "$TAKIM_DIZINI/model" \
  --sonuc "$CIKTI_DIZINI/sonuc.json" \
  --provider tidl \
  --overlap 0.20 \
  --conf 0.05
