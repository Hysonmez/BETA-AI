#!/usr/bin/env bash
# tasia: test-seti/ üzerinde segmentasyon (mIoU) ve hız ölçümü; $CIKTI_DIZINI/sonuc.json yazar.
# TIDL derleme çıktıları model/tidl/ altındaysa hızlandırıcı, değilse CPU kullanılır.
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/degerlendir.py --test-seti "${TEST_SETI:-test-seti}" --sonuc "${CIKTI_DIZINI:-.}/sonuc.json"
