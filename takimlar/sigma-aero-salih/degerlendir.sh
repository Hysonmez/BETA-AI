#!/usr/bin/env bash
# T3 Gemstone Challenge resmi offline degerlendirme betigi.
# Nihai model: Curve-Denoise v4 (8-bit, C7x NPU - TIDLExecutionProvider)
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-/tmp/sigma_aero_salih_cikti}"

mkdir -p "$CIKTI_DIZINI"

python3 "$TAKIM_DIZINI/src/degerlendir.py" \
  --model "$TAKIM_DIZINI/model/curve_denoise_v4_240x320.onnx" \
  --test-seti "$TEST_SETI" \
  --artifacts "$TAKIM_DIZINI/model/artifacts_v4" \
  --sonuc "$CIKTI_DIZINI/sonuc.json"
