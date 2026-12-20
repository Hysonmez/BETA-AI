#!/usr/bin/env bash
# DUP4 T3 GEMSTONE değerlendirme betiği. V19 tespit modelini test-seti üzerinde çalıştırır.
# İnternet kullanmaz. Ayrıntılar: olcum/README.md
set -euo pipefail

if [ -z "${TEST_SETI:-}" ] || [ -z "${CIKTI_DIZINI:-}" ] || [ -z "${TAKIM_DIZINI:-}" ]; then
  echo "TEST_SETI, TAKIM_DIZINI ve CIKTI_DIZINI gerekli" >&2
  exit 1
fi

cd "$TAKIM_DIZINI"

python3 src/degerlendir.py \
  --test-seti "$TEST_SETI" \
  --model "$TAKIM_DIZINI/model/v19_best.onnx" \
  --sonuc "$CIKTI_DIZINI/sonuc.json"
