#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasörünün kopyasında, internet bağlantısı
# olmadan çalıştırır. Model kurulum aşamasında hazırlanmıştır (kurulum.sh: ONNX parçalarının
# birleştirilmesi ve SHA256 doğrulaması; derlenmiş TIDL dosyaları model/artifacts/ altındadır).
#
# Tanımlı ortam değişkenleri: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI
# Çıktı: $CIKTI_DIZINI/sonuc.json (mAP@0.5, FPS, gecikme) ve tahminler.json
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/degerlendir.py \
    --test-seti "${TEST_SETI:-test-seti}" \
    --sonuc "${CIKTI_DIZINI:-cikti}/sonuc.json" \
    --model model/arac_tipi_yolo26m_640_tidl.onnx \
    --artifacts model/artifacts
