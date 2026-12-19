#!/usr/bin/env bash
set -euo pipefail

cd "${TAKIM_DIZINI:?}"
mkdir -p "${CIKTI_DIZINI:?}"
tahminler="$CIKTI_DIZINI/tahminler.csv"
python3 -B -m src.juri_tahmin "${TEST_SETI:?}/ornekler" "$tahminler"
# Etiketler yalnızca ikinci sürece verilir.
python3 -B -m src.puanla "$tahminler" "$TEST_SETI/etiketler.csv" "$CIKTI_DIZINI/sonuc.json"
