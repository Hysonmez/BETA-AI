#!/usr/bin/env bash
# Modeli test-seti/ üzerinde çalıştırır ve $CIKTI_DIZINI/sonuc.json dosyasını yazar.
# İnternet bağlantısı gerektirmez.
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"
mkdir -p "$CIKTI_DIZINI"

"${PYTHON:-python3}" "$TAKIM_DIZINI/src/degerlendir.py" \
  --test-seti "$TEST_SETI" --sonuc "$CIKTI_DIZINI/sonuc.json"
