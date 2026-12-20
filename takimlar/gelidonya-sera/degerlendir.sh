#!/usr/bin/env bash
# Değerlendirme betiği: olcum/calistir.py bunu internetsiz çalıştırır (olcum/README.md).
# Modeli test-seti/ ile çalıştırır ve $CIKTI_DIZINI/sonuc.json dosyasını yazar.
#   TAKIM_DIZINI  takım klasörünün çalışma kopyası   TEST_SETI  test-seti/ yolu   CIKTI_DIZINI  sonuç klasörü
set -euo pipefail
cd "${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"

python3 src/degerlendir.py --test-seti "${TEST_SETI:-test-seti}" --sonuc "${CIKTI_DIZINI:-.}/sonuc.json"
