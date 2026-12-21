#!/usr/bin/env bash
# OxiGuard değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe, internet
# bağlantısı olmadan çalıştırır. Modeli test-seti/ ile çalıştırıp $CIKTI_DIZINI/sonuc.json yazar.
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/degerlendir.py \
    --test-seti "${TEST_SETI:-test-seti}" \
    --sonuc "${CIKTI_DIZINI:-.}/sonuc.json"
