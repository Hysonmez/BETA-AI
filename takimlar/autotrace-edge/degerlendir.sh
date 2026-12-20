#!/usr/bin/env bash
# Değerlendirme betiği: dron görüntülerinde insan tespiti, metrik mAP@0.5. olcum/calistir.py bu dosyayı takım klasörünün
# çalışma kopyasında, internet bağlantısı olmadan ve süre sınırıyla çalıştırır.
#
# Tanımlı ortam değişkenleri (olcum/README.md):
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
#
# Çıktı: $CIKTI_DIZINI/sonuc.json
#   zorunlu: metrik_adi (metin), metrik_degeri (sayı)
#   isteğe bağlı: fps, gecikme_ort_ms, gecikme_p95_ms, ornek_sayisi (sayı), ek_metrikler (ad -> sayı)
#
# Yalnız CPU karşılaştırması için: AUTOTRACE_CPU=1 bash degerlendir.sh
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"
mkdir -p "$CIKTI_DIZINI"
# Görüntü 3x2 örtüşmeli parçada işlenir (küçük insanlar için; test-seti CPU denemesi:
# 1x1 mAP 0.036, 2x2 0.091, 3x2 0.127, 4x3 0.142).
export AUTOTRACE_PARCA="${AUTOTRACE_PARCA:-3x2}"

python3 "$TAKIM_DIZINI/src/degerlendir.py" \
    --test-seti "$TEST_SETI" \
    --model-dizini "$TAKIM_DIZINI/model" \
    --sonuc "$CIKTI_DIZINI/sonuc.json"
