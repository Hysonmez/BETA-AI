#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe, internetsiz ve takımın
# venv'i etkinken çalıştırır (ayrıntılar: olcum/README.md).
#
# Ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörü (verilmezse bu betiğin klasörü)
#   TEST_SETI      test-seti/ klasörü (verilmezse $TAKIM_DIZINI/test-seti)
#   CIKTI_DIZINI   sonuc.json ve örnek görsellerin yazılacağı klasör (zorunlu)
#
# Bilgisayarda elle (TIDL olmadan, CPU ile) çalıştırma örneği:
#   CIKTI_DIZINI=/tmp/gg-cikti bash degerlendir.sh
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
: "${CIKTI_DIZINI:?CIKTI_DIZINI tanımlı olmalı}"

cd "$TAKIM_DIZINI"
mkdir -p "$CIKTI_DIZINI"
python3 -m src.degerlendir --test-seti "$TEST_SETI" --cikti "$CIKTI_DIZINI"
