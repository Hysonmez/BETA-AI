#!/usr/bin/env bash
# Değerlendirme: test-seti/kayitlar/<sinif>/*.csv kayıtlarını ONNX modeliyle sınıflandırır, sonuc.json yazar.
# Ortam değişkenleri olcum/calistir.py tarafından verilir (TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI).
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/degerlendir.py --test-seti "${TEST_SETI:-test-seti}" --sonuc "${CIKTI_DIZINI:-.}/sonuc.json"
