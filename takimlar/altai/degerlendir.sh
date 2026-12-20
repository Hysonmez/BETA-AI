#!/usr/bin/env bash
# Çatlak Radarı - jürinin çalıştırdığı değerlendirme betiği.
# olcum/calistir.py şu değişkenleri tanımlar: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI.
# Elle denemek için (takım klasöründen): sudo bash -c "source /opt/t3-edgeai-env && bash degerlendir.sh"
set -euo pipefail
TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti_yerel}"
cd "$TAKIM_DIZINI"
python3 src/degerlendir.py \
    --test-seti "$TEST_SETI" \
    --model model/model.onnx \
    --artifacts model/artifacts \
    --cikti "$CIKTI_DIZINI"
