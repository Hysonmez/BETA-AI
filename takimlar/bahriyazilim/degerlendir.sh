#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ -z "${CIKTI_DIZINI:-}" ]]; then
  CIKTI_DIZINI="$(mktemp -d "$PWD/sonuclar-XXXXXXXX")"
fi
echo "AQUA / ${AQUA_MOTOR:-auto} | Çıktı $CIKTI_DIZINI"
python3 -B src/yonet.py "${TEST_SETI:-$PWD/test-seti}" "$CIKTI_DIZINI"
