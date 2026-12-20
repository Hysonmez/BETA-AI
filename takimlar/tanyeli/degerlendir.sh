#!/usr/bin/env bash
# Değerlendirme betiği: İHA tespit modelini test-seti/ üzerinde kartın hızlandırıcısında (TIDL) çalıştırır,
# mAP@0.5, FPS ve gecikmeyi $CIKTI_DIZINI/sonuc.json dosyasına yazar. İnternet gerektirmez.
#
# Tanımlı ortam değişkenleri (olcum/calistir.py): TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/degerlendir.py \
    --test-seti "${TEST_SETI:-test-seti}" \
    --sonuc "${CIKTI_DIZINI:-cikti}/sonuc.json" \
    --model model/model.onnx \
    --artifacts model/artifacts
