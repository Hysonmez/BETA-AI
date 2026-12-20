#!/usr/bin/env bash
# V1.3 hazırlık betiği. Jüri degerlendir.sh çalıştırır; bu dosya onun yerine geçmez.
# Ortam, olcum/README.md ile aynıdır: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI.
# Çalışma dizini takım klasörünün kopyasıdır. Çıkış 0 yalnız sonuc.json yazılırsa geçerlidir.
set -euo pipefail

if [ -z "${TEST_SETI:-}" ] || [ -z "${CIKTI_DIZINI:-}" ]; then
  echo "TEST_SETI ve CIKTI_DIZINI gerekli" >&2
  exit 1
fi

if [ -n "${TAKIM_DIZINI:-}" ]; then
  cd "$TAKIM_DIZINI"
fi

python3 src/evaluation/calistir_v13.py --test-seti "$TEST_SETI" --cikti "$CIKTI_DIZINI"
