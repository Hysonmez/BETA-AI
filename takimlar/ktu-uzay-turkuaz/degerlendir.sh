#!/usr/bin/env bash
# Değerlendirme betiği: test-seti/ üzerinde az örnekli anomali tespitini ölçer ve
# $CIKTI_DIZINI/sonuc.json dosyasını yazar (ayrıntılar: src/evaluate.py, README.md).
# Ağ, root olarak çalıştırıldığında C7x/MMA hızlandırıcısında (TIDL) çalışır; ayrıca 30
# görüntüde yalnız CPU ile çalıştırılıp hız ve sapma karşılaştırması eklenir.
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"
TEST_SETI="${TEST_SETI:-test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-cikti}"
python3 src/evaluate.py \
    --test-set "$TEST_SETI" \
    --model model \
    --out "$CIKTI_DIZINI/sonuc.json" \
    --cpu-compare 30
