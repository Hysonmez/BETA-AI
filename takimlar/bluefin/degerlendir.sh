#!/usr/bin/env bash
# Değerlendirme betiği: internet bağlantısı gerektirmez; model, test verisi ve kütüphaneler
# kurulum aşamasında hazırdır. Sonuç: $CIKTI_DIZINI/sonuc.json
set -euo pipefail

cd "${TAKIM_DIZINI:-.}"
mkdir -p "$CIKTI_DIZINI"

python3 src/degerlendir.py \
    --model "model/best.onnx" \
    --test-seti "$TEST_SETI" \
    --sonuc "$CIKTI_DIZINI/sonuc.json"
