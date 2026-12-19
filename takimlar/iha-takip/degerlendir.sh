#!/usr/bin/env bash
# Takip başarımı: test-seti/ videolarında takipçi tek başına (A) ve takipçi + kurtarma modülü (B).
# Dedektör (YOLOX-s-lite) TIDL ile C7x/MMA hızlandırıcısında, takipçi (VitTrack) ve kurtarma
# modülü A53 işlemcide çalışır. Ek Python paketi gerekmez: numpy, OpenCV ve onnxruntime (TIDL)
# referans ortamda hazır gelir.
#
# Tanımlı ortam değişkenleri (olcum/calistir.py): TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/degerlendir.py --test-seti "${TEST_SETI:-test-seti}" --model-dizini model \
    --sonuc "${CIKTI_DIZINI:-/tmp/iha-takip}/sonuc.json"
