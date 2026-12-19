#!/usr/bin/env bash
# CorvusAI - Jüri Heyeti'nin olcum/calistir.py ile çalıştırdığı değerlendirme betiği.
#
# calistir.py bu betiği root olarak, /opt/t3-edgeai-env yüklüyken ve internet kapalıyken
# çalıştırır ve şu ortam değişkenlerini verir:
#   TAKIM_DIZINI  takimlar/corvusai klasörü
#   TEST_SETI     test-seti klasörü
#   CIKTI_DIZINI  sonuc.json'un yazılacağı klasör
#
# Model, kartın NPU'sunda (C7x, TIDL) çalışır; ayrıntılar src/degerlendir.py içinde.
set -euo pipefail

: "${TAKIM_DIZINI:?TAKIM_DIZINI tanımlı değil}"
: "${TEST_SETI:?TEST_SETI tanımlı değil}"
: "${CIKTI_DIZINI:?CIKTI_DIZINI tanımlı değil}"

python3 "$TAKIM_DIZINI/src/degerlendir.py" \
    --model-dizini "$TAKIM_DIZINI/model" \
    --test-seti "$TEST_SETI" \
    --cikti "$CIKTI_DIZINI/sonuc.json"
