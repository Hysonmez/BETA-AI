#!/usr/bin/env bash
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(pwd)}"
TEST_SETI="${TEST_SETI:-${TAKIM_DIZINI}/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-${TAKIM_DIZINI}/cikti}"

mkdir -p "$CIKTI_DIZINI"

# Referans ortamda TIDL NPU ortam degiskenleri yuklu degilse yukle
if [ -f /opt/t3-edgeai-env ]; then
  # shellcheck disable=SC1091
  source /opt/t3-edgeai-env >/dev/null 2>&1 || true
fi

python3 "${TAKIM_DIZINI}/src/degerlendir.py" \
  --test-seti "$TEST_SETI" \
  --sonuc "${CIKTI_DIZINI}/sonuc.json" \
  --model-dir "${TAKIM_DIZINI}/model"
