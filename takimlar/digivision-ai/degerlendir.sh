#!/usr/bin/env bash
# Jüri değerlendirmesi: test-seti üzerinde mAP@0.5 + gecikme; $CIKTI_DIZINI/sonuc.json yazar.
# Ortam değişkenleri (olcum/calistir.py verir): TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI
set -euo pipefail
TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"
# TI Edge AI ortamı (TIDLExecutionProvider için)
if [ -f /opt/t3-edgeai-env ]; then
  set +u; source /opt/t3-edgeai-env >/dev/null; set -u
fi
MODEL="$TAKIM_DIZINI/model/yolox_s_lite_960.onnx"
ARTIFACTS="$TAKIM_DIZINI/model/artifacts"
python3 "$TAKIM_DIZINI/src/degerlendir.py" \
  --test-seti "$TEST_SETI" --sonuc "$CIKTI_DIZINI/sonuc.json" \
  --model "$MODEL" --artifacts "$ARTIFACTS"
