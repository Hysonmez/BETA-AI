#!/usr/bin/env bash
# Modeli test-seti/ ile çalıştırıp $CIKTI_DIZINI/sonuc.json yazar (biçim: olcum/README.md).
# model/artifacts varsa TIDL hızlandırıcısı, yoksa CPU kullanılır; hangisi olduğu sonuc.json'dadır.
set -euo pipefail

python3 src/degerlendir.py --test-seti "$TEST_SETI" --sonuc "$CIKTI_DIZINI/sonuc.json"
