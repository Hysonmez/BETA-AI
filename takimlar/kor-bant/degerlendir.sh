#!/usr/bin/env bash
set -euo pipefail
cd "${TAKIM_DIZINI:?}"
python3 -B src/olcum.py "${TEST_SETI:?}" "${CIKTI_DIZINI:?}"
