#!/usr/bin/env bash
set -euo pipefail

cd "${TAKIM_DIZINI:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
TEST_SETI="${TEST_SETI:-$PWD/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$PWD/cikti}"
MOTOR="${MOTOR:-auto}"
mkdir -p "$CIKTI_DIZINI"

if [ "$MOTOR" = "auto" ] && ! timeout -k 10 "${C7X_DENEME_SN:-240}" python3 src/ortam.py --c7x; then
    echo "UYARI: C7x (TIDL) açılamadı ya da yanıt vermedi; değerlendirme işlemcide (CPU) yapılacak" >&2
    MOTOR=cpu
fi

python3 src/degerlendir.py --test-seti "$TEST_SETI" --cikti "$CIKTI_DIZINI" --motor "$MOTOR"

if [ "${EK_OLCUM:-1}" = "1" ]; then
    timeout -k 15 "${EK_OLCUM_SN:-600}" python3 src/ek_olcum.py --test-seti "$TEST_SETI" --cikti "$CIKTI_DIZINI" --motor "$MOTOR" \
        || echo "UYARI: ek ölçüm (C7x-işlemci karşılaştırması) tamamlanamadı; ana sonuç sonuc.json'da geçerli" >&2
fi
