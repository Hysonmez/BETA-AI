#!/usr/bin/env bash
# TAYF değerlendirme betiği (yalnızca numpy + onnxruntime CPU, internetsiz).
# olcum/calistir.py üzerinden çalıştırıldığında TAKIM_DIZINI, TEST_SETI ve CIKTI_DIZINI
# ortam değişkenlerini kullanır; tek başına çalıştırıldığında takım klasörünü varsayılan alır.
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI}"

mkdir -p "$CIKTI_DIZINI"

python3 "$TAKIM_DIZINI/src/degerlendir.py" \
  --test-seti "$TEST_SETI" \
  --model "$TAKIM_DIZINI/model/model_v2b.onnx" \
  --siniflar "$TAKIM_DIZINI/src/siniflar.json" \
  --sonuc "$CIKTI_DIZINI/sonuc.json"
