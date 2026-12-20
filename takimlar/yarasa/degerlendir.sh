#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe çalıştırır
# (ayrıntılar: olcum/README.md). Betik internet bağlantısı olmadan çalışır.
#
# Tanımlı ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
set -euo pipefail

cd "$(dirname "$0")"

MODEL="model/model.onnx"
if [ ! -f "$MODEL" ]; then
  MODEL=""
fi

PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" \
  python3 src/degerlendir.py \
    --test-seti "$TEST_SETI" \
    --sonuc "$CIKTI_DIZINI/sonuc.json" \
    ${MODEL:+--model "$MODEL"}
